//! **A port of codes and scales reads their products** (`lemma_scaled_reads`): the one member of
//! such a port has for number `e` the exact product of a code and of the scale of its block. That a
//! value with the numbers of `scaled_by` has the same at the same place is shown
//! where the port is asked (`checked/ports/weighed.rs`).
//!
//! The two sides meet in one record, [`ScaledRun`], as a plain port and its value do in
//! [`super::ports::RowRun`]. Each number of the view is two cells: the code, in an array that lies
//! row behind row, and the scale, in an array that has one for each block.
//!
//! The view's box may have more coordinates than the three of a member, that no term has to divide.
//! What is asked of the view (`stands_scaled`) speaks of the point that the contract finds for a
//! number, whatever the box is. Where it finds none the item has no such number, and is no item.
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*, readings::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::*, words::*};
use crate::proofs::array_places::ArrayIn;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, CodecId, Scalar, Tensor};
use vstd::prelude::*;

verus! {

/// A weight of codes and scales: `count` codes, in rows of `len`, and in another array a scale for
/// each block of `rows` rows and `columns` columns, `across` of them in a row of blocks.
pub ghost struct ScaledRun {
    /// The codes, one behind the other.
    pub codes: ArrayIn,
    /// The scales, one behind the other.
    pub scales: ArrayIn,
    /// Codes of a row.
    pub len: int,
    /// Rows of a block.
    pub rows: int,
    /// Columns of a block.
    pub columns: int,
    /// Blocks beside each other.
    pub across: int,
    /// How many codes.
    pub count: nat,
}

/// The scale of code `e`, counted from the first scale.
// verus-lint: allow(no-new-open-spec): one place, which both halves of a port's proof unfold
pub open spec fn scale_at(at: ScaledRun, e: int) -> int {
    e / at.len / at.rows * at.across + e % at.len / at.columns
}

/// The codes are floats of 8 bits, and the scales are f32.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each view's proof names
pub open spec fn has_forms(at: ScaledRun) -> bool {
    at.codes.element is F8E4M3Fn && at.scales.element is F32
}

/// **Port `p` reads the weight**: item `i`'s one member has `count` numbers, and the point of
/// number `e`, where there is one, has code `e` in its first cell and the scale of its block in the
/// second. It says nothing of memory.
#[verifier::opaque]
pub open spec fn stands_scaled(p: Port, rd: ByteReading, at: ScaledRun) -> bool {
    let v = p.view;
    &&& p.zero.len() == 0 && v.bounds.len() >= 3 && v.cells.len() == 2
    &&& v.cells[0].buffer == at.codes.buffer && v.cells[0].dtype.width == width(at.codes.element)
    &&& v.cells[1].buffer == at.scales.buffer && v.cells[1].dtype.width == width(at.scales.element)
    &&& has_forms(at) && numbers_by(rd, v.codec, CellReading::Weighed)
    &&& 0 < at.len && 0 < at.rows && 0 < at.columns
    &&& forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, p, i) == 1
    &&& forall|args: Args, i: int| #[trigger] member_len(args, v, i, 0) == at.count
    &&& forall|m: Mem, args: Args, i: int, e: int|
        0 <= e < at.count ==> (#[trigger] elem_point(m, args, v, i, 0, e) matches Some(pt) ==> {
            &&& eval_linear(args, pt, v.lane) == Some(0int)
            &&& eval_affine(m, args, pt, v.cells[0].offset) == Some(
                at.codes.start + e * width(at.codes.element),
            )
            &&& eval_affine(m, args, pt, v.cells[1].offset) == Some(
                at.scales.start + scale_at(at, e) * width(at.scales.element),
            )
        })
}

/// The bytes of code `e`.
// verus-lint: allow(bytes): a number of an array is its bytes in memory
// verus-lint: allow(no-new-open-spec): one place, which both halves of a port's proof unfold
pub open spec fn code_bytes(at: ScaledRun, m: Mem, args: Args, e: int) -> Option<Seq<u8>> {
    element_bytes(m, at.codes.begins(args), at.codes.element, e)
}

/// The bytes of its scale.
// verus-lint: allow(bytes): a number of an array is its bytes in memory
// verus-lint: allow(no-new-open-spec): one place, which both halves of a port's proof unfold
pub open spec fn scale_bytes(at: ScaledRun, m: Mem, args: Args, e: int) -> Option<Seq<u8>> {
    element_bytes(m, at.scales.begins(args), at.scales.element, scale_at(at, e))
}

/// Two byte strings in a row are this pair.
proof fn lemma_pair(cells: Seq<Seq<u8>>, a: Seq<u8>, b: Seq<u8>)
    requires
        cells.len() == 2 && cells[0] == a && cells[1] == b,
    ensures
        cells == seq![a, b],
{
    assert(cells =~= seq![a, b]);
}

/// What a view of two cells reads at a point, where it reads anything.
pub(crate) proof fn lemma_two_cells(cx: CodecEnv, m: Mem, args: Args, v: View, pt: Point)
    requires
        v.cells.len() == 2,
        eval_linear(args, pt, v.lane) == Some(0int),
        view_scalar(cx, m, args, v, pt) is Some,
    ensures
        ({
            let (a, b) = (cell_value(m, args, pt, v.cells[0]), cell_value(m, args, pt, v.cells[1]));
            a is Some && b is Some && view_scalar(cx, m, args, v, pt) == Some(
                (cx.decode)(v.codec, 0, seq![a->0, b->0]),
            )
        }),
{
    let (a, b) = (cell_value(m, args, pt, v.cells[0]), cell_value(m, args, pt, v.cells[1]));
    assert(a is Some && b is Some);
    let cells = Seq::new(v.cells.len(), |k: int| cell_value(m, args, pt, v.cells[k]).unwrap());
    lemma_pair(cells, a->0, b->0);
}

/// **Where the format has a number for a code's byte and a scale's four, it is the product** of
/// the two elements' own numbers.
proof fn lemma_weighed_number(rd: ByteReading, c: CodecId, a: Seq<u8>, b: Seq<u8>)
    requires
        numbers_by(rd, c, CellReading::Weighed),
        a.len() == width(Element::F8E4M3Fn) && b.len() == width(Element::F32),
        (rd.codecs.decode)(c, 0, seq![a, b]) is Finite,
    ensures
        ({
            let (x, y) = (
                own_number(element_of(rd, Element::F8E4M3Fn, a)),
                own_number(element_of(rd, Element::F32, b)),
            );
            x is Finite && y is Finite && (rd.codecs.decode)(c, 0, seq![a, b]) == Scalar::Finite(
                x->Finite_0 * y->Finite_0,
            )
        }),
{
    let (r, bytes) = (CellReading::Weighed, seq![a, b]);
    assert(r.cells().len() == 2);
    assert forall|k: int| 0 <= k < bytes.len() implies (#[trigger] bytes[k]).len() == width(
        r.cells()[k],
    ) by {
        assert(k == 0 || k == 1);
    }
    reveal(numbers_by);
}

/// Code `e` as a number, where memory has it.
// verus-lint: allow(no-new-open-spec): one number, which both halves of a port's proof unfold
pub open spec fn code_number(rd: ByteReading, at: ScaledRun, m: Mem, args: Args, e: int) -> Scalar {
    match code_bytes(at, m, args, e) {
        Some(a) => own_number(element_of(rd, at.codes.element, a)),
        None => Scalar::NonFinite,
    }
}

/// The scale of its block as a number.
// verus-lint: allow(no-new-open-spec): one number, which both halves of a port's proof unfold
pub open spec fn scale_number(
    rd: ByteReading,
    at: ScaledRun,
    m: Mem,
    args: Args,
    e: int,
) -> Scalar {
    match scale_bytes(at, m, args, e) {
        Some(b) => own_number(element_of(rd, at.scales.element, b)),
        None => Scalar::NonFinite,
    }
}

/// The numbers of the weight, where memory has them.
#[verifier::opaque]
pub open spec fn products_of(rd: ByteReading, at: ScaledRun, m: Mem, args: Args) -> Tensor {
    Seq::new(
        at.count,
        |e: int|
            code_number(rd, at, m, args, e)->Finite_0 * scale_number(rd, at, m, args, e)->Finite_0,
    )
}

/// Each code and each scale is there, and is a number.
#[verifier::opaque]
pub open spec fn products_known(rd: ByteReading, at: ScaledRun, m: Mem, args: Args) -> bool {
    forall|e: int|
        0 <= e < at.count ==> (#[trigger] code_number(rd, at, m, args, e)) is Finite
            && scale_number(rd, at, m, args, e) is Finite
}

/// A cell at the place of number `n` of an array has that number's bytes.
proof fn lemma_cell_at((m, args, pt): (Mem, Args, Point), c: Cell, a: ArrayIn, n: int)
    requires
        c.buffer == a.buffer && c.dtype.width == width(a.element),
        args.base.contains_key(a.buffer),
        eval_affine(m, args, pt, c.offset) == Some(a.start + n * width(a.element)),
    ensures
        cell_value(m, args, pt, c) == element_bytes(m, a.begins(args), a.element, n),
{
    assert(cell_addr(m, args, pt, c) == Some(addr_plus(a.begins(args), n * width(a.element))));
}

/// At the point of number `e` the two cells have its code's byte and its scale's four.
proof fn lemma_cells_there(
    (rd, m, args): (ByteReading, Mem, Args),
    (p, at): (Port, ScaledRun),
    (i, e): (int, int),
    pt: Point,
)
    requires
        stands_scaled(p, rd, at) && 0 <= e < at.count,
        args.base.contains_key(at.codes.buffer) && args.base.contains_key(at.scales.buffer),
        elem_point(m, args, p.view, i, 0, e) == Some(pt),
    ensures
        p.view.cells.len() == 2 && eval_linear(args, pt, p.view.lane) == Some(0int),
        cell_value(m, args, pt, p.view.cells[0]) == code_bytes(at, m, args, e),
        cell_value(m, args, pt, p.view.cells[1]) == scale_bytes(at, m, args, e),
{
    reveal(stands_scaled);
    lemma_cell_at((m, args, pt), p.view.cells[0], at.codes, e);
    lemma_cell_at((m, args, pt), p.view.cells[1], at.scales, scale_at(at, e));
}

/// Number `e` of the port, as the contract reads it.
proof fn lemma_scaled_element(
    rd: ByteReading,
    m: Mem,
    args: Args,
    p: Port,
    at: ScaledRun,
    (i, e): (int, int),
)
    requires
        stands_scaled(p, rd, at) && 0 <= e < at.count,
        args.base.contains_key(at.codes.buffer) && args.base.contains_key(at.scales.buffer),
        elem_at(rd.codecs, m, args, p, i, 0, e) matches Some(Scalar::Finite(_)),
    ensures
        ({
            let (a, b) = (code_number(rd, at, m, args, e), scale_number(rd, at, m, args, e));
            a is Finite && b is Finite && elem_at(rd.codecs, m, args, p, i, 0, e) == Some(
                Scalar::Finite(a->Finite_0 * b->Finite_0),
            )
        }),
{
    let v = p.view;
    let pt = elem_point(m, args, v, i, 0, e)->0;
    let (a, b) = (code_bytes(at, m, args, e), scale_bytes(at, m, args, e));
    assert(p.zero.len() == 0 && has_forms(at) && numbers_by(rd, v.codec, CellReading::Weighed)) by {
        reveal(stands_scaled);
    }
    lemma_cells_there((rd, m, args), (p, at), (i, e), pt);
    assert(!zero_at(m, args, p, pt));
    lemma_two_cells(rd.codecs, m, args, v, pt);
    lemma_weighed_number(rd, v.codec, a->0, b->0);
}

/// **What the contract has of the port**: item `i`'s one tensor, the products, and none if one is
/// missing or no number.
pub proof fn lemma_scaled_reads(rd: ByteReading, m: Mem, args: Args, p: Port, at: ScaledRun, i: int)
    requires
        stands_scaled(p, rd, at),
        args.base.contains_key(at.codes.buffer) && args.base.contains_key(at.scales.buffer),
        port_tensors(rd.codecs, m, args, p, i) is Some,
    ensures
        products_known(rd, at, m, args),
        port_tensors(rd.codecs, m, args, p, i) == Some(seq![products_of(rd, at, m, args)]),
{
    let cx = rd.codecs;
    assert(member_count(m, args, p, i) == 1 && member_len(args, p.view, i, 0) == at.count) by {
        reveal(stands_scaled);
    }
    let one = member_tensor(cx, m, args, p, i, 0);
    assert(one is Some);
    let products = products_of(rd, at, m, args);
    reveal(products_of);
    assert forall|e: int| 0 <= e < at.count implies (#[trigger] code_number(
        rd,
        at,
        m,
        args,
        e,
    )) is Finite && scale_number(rd, at, m, args, e) is Finite && one->0[e] == products[e] by {
        assert(elem_at(cx, m, args, p, i, 0, e) matches Some(Scalar::Finite(_)));
        lemma_scaled_element(rd, m, args, p, at, (i, e));
    }
    reveal(products_known);
    assert(one->0 =~= products);
    assert(port_tensors(cx, m, args, p, i)->0 =~= seq![products]);
}

} // verus!
