//! **The element at a point, and when two lines make the same of the same.** A point is the chip,
//! then the place. Here the runs are [`plain`]: nothing is rounded. Where nothing is known of a
//! whole number a run may have any, and [`whole_at`] says that none
//! of a line's is such a one.
#[cfg(verus_keep_ghost)]
use coral_tpu_program::lines::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::number::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::value::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::Element;
use vstd::prelude::*;

verus! {

/// Element `p` of value `v`: on chip `p[0]`, at the place behind it.
pub(crate) open(crate) spec fn val(
    t: ProgramText,
    s: RunInputs,
    v: int,
    p: Seq<int>,
) -> ElementValue {
    value(t.values@, t.kernels@, s, v, p[0], p.skip(1))
}

/// **Nothing is rounded.** What the run names where nothing is known is its own affair.
pub(crate) open(crate) spec fn plain(s: RunInputs) -> bool {
    is_exact(s.meaning)
}

/// The run of a definition has the functions of the chips' run.
pub(crate) open(crate) spec fn runs_as(s: RunInputs, d: RunInputs) -> bool {
    s.meaning.of == d.meaning.of
}

/// **What the line of a value says at a point**, before the run makes an element of it: of a whole
/// number that its type does not have, the run names another.
#[verifier::opaque]
pub open spec fn says(t: ProgramText, s: RunInputs, v: int, p: Seq<int>) -> ElementValue {
    made(
        s,
        t.kernels@,
        line_of(t.values@, v),
        kind_of(t.values@[v]),
        kinds_read(t.values@, v),
        given_to(t.values@, t.kernels@, s, v),
        p[0],
        p.skip(1),
    )
}

/// The run has nothing to name: the number is a float, or one of the type.
pub(crate) open(crate) spec fn sure(e: Element, n: ElementValue) -> bool {
    is_float(e) || is_of_type(e, n)
}

/// The numbers that stand for a take at `p`, by their place in the row.
pub(crate) open(crate) spec fn numbers_read(
    t: ProgramText,
    s: RunInputs,
    at: usize,
    p: Seq<int>,
) -> spec_fn(int) -> ElementValue {
    |a: int| val(t, s, at as int, number_at(p, t.values@[at as int].shape@.len() - 1, a))
}

/// The numbers by which the line of value `v` chooses what it reads are whole ones.
pub(crate) open(crate) spec fn chooses_whole(
    t: ProgramText,
    s: RunInputs,
    v: int,
    p: Seq<int>,
) -> bool {
    match t.values@[v].line {
        Line::Select(on, _, _) => val(t, s, on as int, p) is Int,
        Line::TakeRows { x, at } => forall|a: int|
            0 <= a < t.values@[at as int].shape@.last() ==> #[trigger] numbers_read(t, s, at, p)(
                a,
            ) is Int,
        Line::TakeAlong { at, .. } => val(t, s, at as int, p) is Int,
        Line::PutRows { x, at, new, differ } => put_known(
            list_of(t, s, at),
            (t.chips as int, p[0]),
            put_sizes(t, (x, at)),
            differ,
            row_place(put_sizes(t, (x, at)).1, p),
        ),
        _ => true,
    }
}

/// The line hands on what it reads, or has it from who starts the program. So a whole number there
/// is one of its type already.
pub(crate) open(crate) spec fn hands_on(line: Line) -> bool {
    match line {
        Line::Argument(_)
        | Line::Barrier(_)
        | Line::Transpose { .. }
        | Line::Broadcast { .. }
        | Line::Slice { .. }
        | Line::Reshape(_)
        | Line::Concatenate { .. }
        | Line::AllGather { .. }
        | Line::AllToAll { .. } => true,
        _ => false,
    }
}

/// The line makes a whole number or a truth of a float.
pub(crate) open(crate) spec fn made_of_a_float(t: ProgramText, v: int) -> bool {
    !is_float(t.values@[v].element) && match t.values@[v].line {
        Line::Compare(_, x, _) => is_float(t.values@[x as int].element),
        Line::Convert(x) => is_float(t.values@[x as int].element),
        _ => false,
    }
}

/// **The whole numbers of value `v` at `p` are known**: what its line says is in the type's range,
/// and what it chooses by is a whole number. So the run names none itself.
pub(crate) open(crate) spec fn whole_at(t: ProgramText, s: RunInputs, v: int, p: Seq<int>) -> bool {
    &&& hands_on(t.values@[v].line) || sure(t.values@[v].element, says(t, s, v, p))
    &&& chooses_whole(t, s, v, p)
}

/// The two lines do the same, element by element, each of its own operands.
pub(crate) open(crate) spec fn same_work(a: Line, b: Line) -> bool {
    match (a, b) {
        (Line::Constant(m), Line::Constant(n)) => m == n,
        (Line::Convert(_), Line::Convert(_)) => true,
        (Line::IsFinite(_), Line::IsFinite(_)) => true,
        (Line::Unary(f, _), Line::Unary(g, _)) => f == g,
        (Line::Binary(f, _, _), Line::Binary(g, _, _)) => f == g,
        (Line::Compare(f, _, _), Line::Compare(g, _, _)) => f == g,
        (Line::Select(_, _, _), Line::Select(_, _, _)) => true,
        _ => false,
    }
}

/// A list of places, by the chip, the row, and which number of it.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "proofs alone use it"))]
pub(crate) type List = spec_fn(int, int, int) -> coral_tpu_program::number::ElementValue;

/// The list as the run has it.
pub(crate) open(crate) spec fn list_of(t: ProgramText, s: RunInputs, at: usize) -> List {
    |d: int, u: int, a: int| val(t, s, at as int, seq![d, u, a])
}

/// **The put says something at place `to`**: the numbers are whole, and no two rows are put there.
/// If the text promises that no two rows are the same, that holds on every chip.
#[verifier::opaque]
pub(crate) open(crate) spec fn put_known(
    list: List,
    (chips, c): (int, int),
    (rows, first): (int, Seq<u64>),
    differ: bool,
    to: int,
) -> bool {
    &&& forall|u: int, a: int|
        0 <= u < rows && 0 <= a < first.len() ==> (#[trigger] list(c, u, a)) is Int
    &&& differ ==> forall|d: int|
        0 <= d < chips ==> #[trigger] rows_differ(list, d, rows, first.len())
    &&& !differ ==> one_at_most(slot_of(list, c, first), rows, to)
}

/// The rows, and the dimensions of a place.
pub(crate) open(crate) spec fn put_sizes(t: ProgramText, (x, at): (usize, usize)) -> (
    int,
    Seq<u64>,
) {
    let list = t.values@[at as int].shape@;
    (list[0] as int, t.values@[x as int].shape@.take(list[1] as int))
}

/// The numbers of row `u` on chip `c`.
pub(crate) open(crate) spec fn row_named(list: List, c: int, u: int, k: nat) -> Seq<int> {
    Seq::new(k, |a: int| whole_of(list(c, u, a)))
}

/// The place of the row that the point `p` is in.
pub(crate) open(crate) spec fn row_place(first: Seq<u64>, p: Seq<int>) -> int {
    place_in(first, p.skip(1).take(first.len() as int))
}

/// No two rows of the list on chip `c` are the same.
#[verifier::opaque]
pub(crate) open(crate) spec fn rows_differ(list: List, c: int, rows: int, k: nat) -> bool {
    forall|u: int, w: int|
        0 <= u < w < rows ==> #[trigger] row_named(list, c, u, k) != #[trigger] row_named(
            list,
            c,
            w,
            k,
        )
}

/// Where each row is put, of the dimensions `first`.
pub(crate) open(crate) spec fn slot_of(list: List, c: int, first: Seq<u64>) -> spec_fn(int) -> int {
    |u: int| place_in(first, row_named(list, c, u, first.len()))
}

/// No number stands twice.
pub(crate) open(crate) spec fn differ(s: Seq<u64>) -> bool {
    forall|i: int, j: int| 0 <= i < j < s.len() ==> s[i] != s[j]
}

/// The point where the take at `p` reads number `a` of its place. `r` dimensions of the result are
/// those of the list.
pub(crate) open(crate) spec fn number_at(p: Seq<int>, r: int, a: int) -> Seq<int> {
    p.take(1 + r).push(a)
}

} // verus!
