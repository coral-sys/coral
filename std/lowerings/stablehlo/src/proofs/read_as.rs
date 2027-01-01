//! **What is moved as integers is moved as the numbers that these are read as.**
//!
//! An array of floats that a chip keeps is one of integers to its program, so a row out of the
//! embedding or out of the angles travels as integers, and the next operator reads them in the
//! array's format (`across::read_as`). In the contract the node has the numbers. An integer from
//! memory is a plain integer to the meaning, with nothing said of the number that it stands for: so
//! `lowers` says nothing of the integers themselves, and here it is said of what they are read as.
//!
//! For an operator that picks elements by their places that holds in every run
//! (`lemma_read_moved`). A lookup leaves the integer 0 where a number names no row, and what that
//! is read as is the format's to say. **No item of a unit has such a number**: the contract asks of
//! each live row that its token or position is one of the table's. So it is said of an item whose
//! numbers are (`lemma_read_looked_up`), and a node takes it in the unit's own runs
//! (`compose::lemma_node_in_runs`).
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{across::read_as, lookup::*, moves::*, norm::rows_of, rows::*};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::OpSpec;
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::Lookup;
use vstd::prelude::*;

verus! {

/// The values read as numbers, each as its own type says.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each node's proof names
pub open spec fn all_read(xs: Seq<HloMeaning>, tys: Seq<Ty>) -> Seq<HloMeaning> {
    Seq::new(xs.len(), |a: int| read_as(xs[a], tys[a]))
}

/// The integers of `x`, of type `bits`, may be read as the numbers of `to`.
// verus-lint: allow(no-new-open-spec): the words of a statement, which each node's proof names
pub open spec fn is_read(x: HloMeaning, bits: Ty, to: Ty) -> bool {
    typed_as(x, bits) && !float_format(bits.element) && float_format(to.element) && to.shape
        == bits.shape
}

/// The integers of each operand may be read as its numbers, in the formats that the result has:
/// `bits` and `to` are the result's type and the operands', as integers and as numbers.
#[verifier::opaque]
pub open spec fn are_read(xs: Seq<HloMeaning>, bits: (Ty, Seq<Ty>), to: (Ty, Seq<Ty>)) -> bool {
    &&& bits.1.len() == xs.len() && to.1.len() == xs.len()
    &&& forall|a: int| 0 <= a < xs.len() ==> is_read(#[trigger] xs[a], bits.1[a], to.1[a])
    &&& forall|a: int|
        0 <= a < xs.len() ==> (#[trigger] bits.1[a]).element == bits.0.element && to.1[a].element
            == to.0.element
}

/// Each of the first `count` elements is taken from one of `many` operands.
#[verifier::opaque]
pub open spec fn picks_among(from: Origin, count: int, many: int) -> bool {
    forall|e: int| 0 <= e < count ==> 0 <= (#[trigger] from(e)).0 < many
}

/// **Integers moved on a chip are numbers moved.**
pub proof fn lemma_read_moved_on(
    out: HloMeaning,
    xs: Seq<HloMeaning>,
    c: int,
    (rows, count): (int, int),
    from: Origin,
    bits: (Ty, Seq<Ty>),
    to: (Ty, Seq<Ty>),
)
    requires
        moved_on(out, xs, c, rows, count, from),
        is_read(out, bits.0, to.0) && are_read(xs, bits, to),
        picks_among(from, count, xs.len() as int),
    ensures
        moved_on(read_as(out, to.0), all_read(xs, to.1), c, rows, count, from),
{
    let (new, news) = (read_as(out, to.0), all_read(xs, to.1));
    reveal(moved_on);
    assert forall|w: RunStart, i: int, e: int|
        (w.exact || !float_format(new(w).ty.element)) && 0 <= c < w.chips && 0 <= i < rows && 0 <= e
            < count implies #[trigger] cell(new(w), c, i, e) == cell(
        news[from(e).0](w),
        c,
        i,
        from(e).1,
    ) by {
        let (a, q) = from(e);
        assert(0 <= a < xs.len()) by {
            reveal(picks_among);
        }
        reveal(are_read);
        assert(is_read(xs[a], bits.1[a], to.1[a]));
        assert(bits.1[a].element == bits.0.element && to.1[a].element == to.0.element);
        reveal(typed_as);
        assert(out(w).ty == bits.0 && xs[a](w).ty == bits.1[a]);
        assert(cell(out(w), c, i, e) == cell(xs[a](w), c, i, q));
    }
}

/// The same on every chip.
pub proof fn lemma_read_moved(
    out: HloMeaning,
    xs: Seq<HloMeaning>,
    rows: int,
    count: int,
    from: Origin,
    bits: (Ty, Seq<Ty>),
    to: (Ty, Seq<Ty>),
)
    requires
        moved(out, xs, rows, count, from),
        is_read(out, bits.0, to.0) && are_read(xs, bits, to),
        picks_among(from, count, xs.len() as int),
    ensures
        moved(read_as(out, to.0), all_read(xs, to.1), rows, count, from),
{
    reveal(moved);
    assert forall|c: int| #[trigger]
        moved_on(read_as(out, to.0), all_read(xs, to.1), c, rows, count, from) by {
        assert(moved_on(out, xs, c, rows, count, from));
        lemma_read_moved_on(out, xs, c, (rows, count), from, bits, to);
    }
}

/// **An operator that picks is right of the numbers**, where it moved the integers.
pub proof fn lemma_read_lowers<A: OpSpec>(
    words: Seq<nat>,
    rows: int,
    out: HloMeaning,
    xs: Seq<HloMeaning>,
    from: Origin,
    bits: (Ty, Seq<Ty>),
    to: (Ty, Seq<Ty>),
)
    requires
        to.0.shape.len() == 2,
        moved(out, xs, rows, to.0.shape[1] as int, from),
        picks::<A>(words, xs.len(), to.0.shape[1] as nat, from),
        is_read(out, bits.0, to.0) && are_read(xs, bits, to),
        picks_among(from, to.0.shape[1] as int, xs.len() as int),
    ensures
        lowers::<A>(words, rows, as_rows(all_read(xs, to.1)), read_as(out, to.0)),
{
    let (new, news) = (read_as(out, to.0), all_read(xs, to.1));
    assert(all_read(xs, to.1).len() == xs.len());
    lemma_read_moved(out, xs, rows, to.0.shape[1] as int, from, bits, to);
    assert(typed_as(new, to.0)) by {
        reveal(typed_as);
    }
    assert forall|a: int, w: RunStart| 0 <= a < news.len() implies (#[trigger] news[a](
        w,
    )).ty.element == to.0.element by {
        reveal(are_read);
        assert(is_read(xs[a], bits.1[a], to.1[a]));
        assert(bits.1[a].element == bits.0.element && to.1[a].element == to.0.element);
    }
    lemma_moves::<A>(words, rows, news, new, to.0, from);
}

/// The one operand of a slice and of a repeated slice is there.
pub proof fn lemma_one_operand(columns: int, first: int, some: int, count: int)
    ensures
        picks_among(run_from(columns, first, some), count, 1),
        picks_among(run_again(first, some), count, 1),
{
    reveal(picks_among);
}

/// Every number of item `i`'s row on chip `c` is an integer that names a row of the table.
#[verifier::opaque]
pub open spec fn names_rows_of(numbers: HloValue, entries: int, c: int, i: int) -> bool {
    forall|p: int|
        0 <= p < numbers.ty.shape[1] ==> (#[trigger] cell(numbers, c, i, p) matches HloNum::Int(n)
            && 0 <= n < entries)
}

/// **Rows looked up as integers are the lookup of the numbers**, for an item whose numbers name
/// rows of the table. `v`: the numbers of the rows, the table and what was looked up in it.
pub(crate) proof fn lemma_read_looked_up(
    words: Seq<nat>,
    s: LookupSizes,
    v: (HloMeaning, HloMeaning, HloMeaning),
    given: Ty,
    bits: (Ty, Ty),
    to: (Ty, Ty),
    of: (RunStart, int, int),
)
    requires
        words == seq![s.places as nat, s.entries as nat, s.width as nat],
        s.places * s.width <= u64::MAX,
        looks_up(v.2, v.0, v.1, s),
        typed_as(v.0, given) && given.shape == seq![s.rows, s.places] && !float_format(
            given.element,
        ),
        is_read(v.1, bits.0, to.0) && to.0.shape == seq![s.entries, s.width],
        is_read(v.2, bits.1, to.1) && to.1.shape == rows_of(s.rows, s.places, s.width),
        bits.0.element == bits.1.element && to.0.element == to.1.element,
        of.0.exact && 0 <= of.1 < of.0.chips && 0 <= of.2 < s.rows,
        names_rows_of((v.0)(of.0), s.entries as int, of.1, of.2),
    ensures
        lowers_at::<Lookup>(
            words,
            seq![OperandMeaning::Rows(v.0), OperandMeaning::Flat(read_as(v.1, to.0))],
            read_as(v.2, to.1),
            of.0,
            of.1,
            of.2,
        ),
{
    let (w, c, i) = of;
    let read = (v.0, read_as(v.1, to.0), read_as(v.2, to.1));
    reveal(typed_as);
    assert((v.0)(w).ty == given && (v.1)(w).ty == bits.0 && (v.2)(w).ty == bits.1);
    assert(looks_up_at(read, s, of)) by {
        reveal(looks_up_at);
        assert forall|p: int, q: int|
            #![trigger cell((read.2)(w), c, i, p * s.width + q), cell((read.0)(w), c, i, p)]
            0 <= p < s.places && 0 <= q < s.width && cell((read.0)(w), c, i, p) is Int implies cell(
            (read.2)(w),
            c,
            i,
            p * s.width + q,
        ) == entry_or_zero(
            (read.1)(w),
            c,
            s.entries as int,
            cell((read.0)(w), c, i, p)->Int_0,
            q,
        ) by {
            let n = cell((v.0)(w), c, i, p)->Int_0;
            assert(0 <= n < s.entries) by {
                reveal(names_rows_of);
            }
            assert(cell((v.2)(w), c, i, p * s.width + q) == ((v.1)(w).at)(c, seq![n, q])) by {
                reveal(looks_up);
            }
        }
    }
    lemma_lookup_at(words, s, read, (given, to.0), of);
}

} // verus!
