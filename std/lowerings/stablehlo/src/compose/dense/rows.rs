//! A view that reads no word, as a run of an array: a row an item, or the same numbers for all.
//! What it says of the view is proved ([`rows_or_shared`]): the port and the output that have it
//! stand in that run, which is what their proofs take.
use super::super::sums::{equal_sums, linear_form};
use super::super::view::Not;
use super::{Columns, Stands};
#[cfg(verus_keep_ghost)]
use super::super::sums::same_sum;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::width, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{array_places::ArrayIn, outputs::as_port, ports::*};
use coral_plan_schema::data::{LinearWire, VarWire, ViewWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::member_count;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_nonincreasing, lemma_fundamental_div_mod},
    mul::*,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

/// The run of these columns, of the array of type `e` that begins at byte `start` of the buffer.
// verus-lint: allow(no-new-open-spec): the words of a promise, which each port's and output's proof takes
pub(crate) open spec fn run_of_columns(
    v: View,
    c: Columns,
    shared: bool,
    e: Element,
    start: int,
) -> RowRun {
    RowRun {
        array: ArrayIn { buffer: v.cells[0].buffer, start, element: e },
        row: c.row as int,
        first: c.first as int,
        width: c.width as int,
        count: c.count as nat,
        shared,
    }
}

/// **The view stands in this run**, whatever type of the cell's width its numbers have, if the
/// view's codec is that type's. The array begins at byte `start` of its buffer.
#[verifier::opaque]
pub(crate) open spec fn reads_columns(v: View, c: Columns, shared: bool, start: int) -> bool {
    forall|rd: crate::meaning::border::ByteReading, e: Element|
        (rd.codec)(e) == v.codec && width(e) == v.cells[0].dtype.width ==> #[trigger] stands_in(
            as_port(v),
            rd,
            run_of_columns(v, c, shared, e, start),
        )
}

/// What a sum adds: a byte, a step from item to item, and one from element to element.
pub(crate) struct ViewSteps {
    /// The byte, or the word, of item 0's element 0.
    pub constant: i64,
    /// From item to item.
    pub item: i64,
    /// From element to element.
    pub element: i64,
}

/// What such a sum is at a point of the one member.
pub(crate) open spec fn stepped(s: ViewSteps, pt: Point) -> int {
    s.constant + s.item * pt[0] + s.element * pt[2]
}

/// The steps of a sum over a view's three coordinates; the second is the member, always 0.
pub(crate) fn steps_of(l: &LinearWire) -> (r: Result<ViewSteps, Not>)
    ensures
        r matches Ok(s) ==> forall|args: Args, pt: Point|
            pt.len() == 3 && pt[1] == 0 ==> #[trigger] eval_linear(args, pt, read_linear(*l))
                == Some(stepped(s, pt)),
{
    let other = "an offset by something other than the item and the element";
    if !l.stride_terms.is_empty() {
        return Err("an offset by strides that a table gives");
    }
    let mut s = ViewSteps { constant: l.constant, item: 0, element: 0 };
    let mut i = 0;
    let ghost ts = read_linear(*l).terms;
    proof {
        assert forall|args: Args, pt: Point| #[trigger]
            sum_terms(args, pt, ts, 0) == Some(s.item * pt[0] + s.element * pt[2]) by {
            lemma_mul_basics(pt[0]);
            lemma_mul_basics(pt[2]);
        }
    }
    while i < l.terms.len()
        invariant
            i <= l.terms.len(),
            ts == read_linear(*l).terms,
            ts.len() == l.terms.len(),
            s.constant == l.constant,
            forall|args: Args, pt: Point|
                pt.len() == 3 && pt[1] == 0 ==> #[trigger] sum_terms(args, pt, ts, i as nat)
                    == Some(s.item * pt[0] + s.element * pt[2]),
        decreases l.terms.len() - i,
    {
        let n = l.terms[i].0;
        let ghost was = s;
        let ghost term = ts[i as int];
        let at = match &l.terms[i].1 {
            VarWire::Dim(d) => *d,
            _ => return Err(other),
        };
        if at == 0 {
            match s.item.checked_add(n) {
                Some(sum) => s.item = sum,
                None => return Err("a number of more than 64 bits"),
            }
        } else if at == 2 {
            match s.element.checked_add(n) {
                Some(sum) => s.element = sum,
                None => return Err("a number of more than 64 bits"),
            }
        } else if at != 1 {
            return Err(other);
        }
        proof {
            assert(term == (n as int, read_var(l.terms@[i as int].1)));
            assert forall|args: Args, pt: Point|
                pt.len() == 3 && pt[1] == 0 implies #[trigger] sum_terms(
                args,
                pt,
                ts,
                (i + 1) as nat,
            ) == Some(s.item * pt[0] + s.element * pt[2]) by {
                assert(sum_terms(args, pt, ts, i as nat) == Some(
                    was.item * pt[0] + was.element * pt[2],
                ));
                let (x, z) = (pt[0], pt[2]);
                lemma_mul_is_distributive_add_other_way(x, was.item as int, n as int);
                lemma_mul_is_distributive_add_other_way(z, was.element as int, n as int);
            }
        }
        i += 1;
    }
    proof {
        reveal_with_fuel(sum_strides, 1);
    }
    Ok(s)
}

/// The number that a sum is at every point, if it reads nothing.
fn always(l: &LinearWire) -> (r: Option<i64>)
    ensures
        r matches Some(n) ==> forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(*l)) == Some(n as int),
{
    if l.terms.is_empty() && l.stride_terms.is_empty() {
        proof {
            reveal_with_fuel(sum_terms, 1);
            reveal_with_fuel(sum_strides, 1);
        }
        Some(l.constant)
    } else {
        None
    }
}

/// The sum is the number `n` at every point.
pub(crate) fn is_always(l: &LinearWire, n: i64) -> (r: bool)
    ensures
        r ==> forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(*l)) == Some(n as int),
{
    match always(l) {
        Some(k) => k == n,
        None => false,
    }
}

/// `n` as a whole number of steps of `by`.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
pub(crate) fn whole_steps(n: i64, by: u64) -> (r: Option<u64>)
    ensures
        r matches Some(k) ==> by > 0 && k * by == n && k <= i64::MAX,
{
    if n < 0 || by == 0 {
        return None;
    }
    let n = n as u64;
    if n % by != 0 {
        return None;
    }
    proof {
        lemma_fundamental_div_mod(n as int, by as int);
        lemma_mul_is_commutative(by as int, (n / by) as int);
        lemma_div_nonincreasing(n as int, by as int);
    }
    Some(n / by)
}

/// `n`, counted from `start`, as a whole number of steps of `by`.
pub(crate) fn steps_from(n: i64, start: i64, by: u64) -> (r: Option<u64>)
    ensures
        r matches Some(k) ==> by > 0 && start + k * by == n && k <= i64::MAX,
{
    match n.checked_sub(start) {
        Some(n) => whole_steps(n, by),
        None => None,
    }
}

/// The view's bound for its items is the unit's count of them, wherever it has a value.
#[verifier::opaque]
pub(crate) open spec fn counts_items(v: View, items: Linear) -> bool {
    v.bounds.len() == 3 && forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[0])) is Some ==> eval_linear(
            args,
            pt,
            v.bounds[0],
        ) == eval_linear(args, pt, items)
}

/// What every view of rows is: one cell a point, one member an item, and `count` numbers of it.
pub(crate) open spec fn is_plain(v: ViewWire, count: int) -> bool {
    &&& v.cells@.len() == 1 && v.rank == 3 && v.bounds@.len() == 3 && 0 < count <= i64::MAX
    &&& forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, read_linear(v.lane)) == Some(0int)
    &&& forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, read_linear(v.bounds@[1])) == Some(1int)
    &&& forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, read_linear(v.bounds@[2])) == Some(count)
}

/// The count of a row's numbers in such a view, of the unit's items.
pub(crate) fn plain(v: &ViewWire, items: &LinearWire) -> (r: Result<u64, Not>)
    ensures
        r matches Ok(count) ==> is_plain(*v, count as int) && counts_items(
            read_view(*v),
            read_linear(*items),
        ),
{
    if v.cells.len() != 1 {
        return Err("a value of more than one cell");
    }
    if v.rank != 3 || v.bounds.len() != 3 {
        return Err("a coordinate more than the item, the member and the element");
    }
    if !is_always(&v.lane, 0) {
        return Err("a value that is a part of its cell");
    }
    let none: Vec<bool> = Vec::new();
    if !equal_sums(&linear_form(&v.bounds[0], none.as_slice())?, items) {
        return Err("another number of items than the unit has");
    }
    if !is_always(&v.bounds[1], 1) {
        return Err("more than one member an item");
    }
    let count = match always(&v.bounds[2]) {
        Some(n) if n > 0 => n as u64,
        _ => return Err("a row of no fixed length"),
    };
    proof {
        lemma_view_parts(*v);
        assert(counts_items(read_view(*v), read_linear(*items))) by {
            reveal(counts_items);
            reveal(same_sum);
            reveal(super::super::sums::zeros_at);
        }
    }
    Ok(count)
}

/// **The run that a view without words reads**, where it is one: rows, an item each, or numbers
/// that all items share.
pub(crate) fn rows_or_shared(v: &ViewWire, items: &LinearWire, start: i64) -> (r: Result<
    Stands,
    Not,
>)
    ensures
        r matches Ok(s) ==> counts_items(read_view(*v), read_linear(*items)) && match s {
            Stands::Rows(c) => reads_columns(read_view(*v), c, false, start as int),
            Stands::Shared { first, count } => reads_columns(
                read_view(*v),
                Columns { width: 0, row: 0, first, count },
                true,
                start as int,
            ),
            Stands::Picked { .. } => false,
        },
{
    let count = plain(v, items)?;
    if !v.guards.is_empty() {
        return Err("a condition on which numbers are there");
    }
    let cell = &v.cells[0];
    if !cell.offset.words.is_empty() {
        return Err("an offset by more than one index word");
    }
    let s = steps_of(&cell.offset.linear)?;
    if cell.width > i64::MAX as u64 || (count != 1 && s.element != cell.width as i64) {
        return Err("the numbers of a row do not stand side by side");
    }
    let Some(first) = steps_from(s.constant, start, cell.width) else {
        return Err("a place inside a number");
    };
    // The step of a view with one item leads to no item.
    let step = if is_always(&v.bounds[0], 1) {
        0
    } else {
        s.item
    };
    if step == 0 {
        let c = Columns { width: 0, row: 0, first, count };
        proof {
            lemma_reads(*v, s, c, true, start as int);
        }
        return Ok(Stands::Shared { first, count });
    }
    let Some(width) = whole_steps(step, cell.width) else {
        return Err("a place inside a number");
    };
    let c = Columns { width, row: first / width, first: first % width, count };
    if c.first + count > width {
        return Err("a row that goes on in the next one");
    }
    proof {
        lemma_fundamental_div_mod(first as int, width as int);
        lemma_mul_is_commutative(width as int, c.row as int);
        lemma_reads(*v, s, c, false, start as int);
    }
    Ok(Stands::Rows(c))
}

/// The parts of a view that the reader looks at.
pub(crate) proof fn lemma_view_parts(v: ViewWire)
    ensures
        ({
            let r = read_view(v);
            &&& r.rank == v.rank && r.bounds.len() == v.bounds@.len() && r.guards.len()
                == v.guards@.len() && r.cells.len() == v.cells@.len()
            &&& r.lane == read_linear(v.lane) && r.codec.0 == v.codec
            &&& forall|k: int|
                0 <= k < v.bounds@.len() ==> #[trigger] r.bounds[k] == read_linear(v.bounds@[k])
            &&& forall|k: int|
                0 <= k < v.cells@.len() ==> #[trigger] r.cells[k] == read_cell(v.cells@[k])
        }),
{
    reveal(read_view);
}

/// The place of a number, in bytes, is that of the run's number.
proof fn lemma_place(s: ViewSteps, c: Columns, shared: bool, w: int, i: int, e: int, start: int)
    requires
        w > 0,
        c.count == 1 ==> e == 0,
        c.count != 1 ==> s.element == w,
        shared ==> c.row == 0 && s.constant == start + c.first * w && (s.item == 0 || i == 0),
        !shared ==> s.constant == start + (c.row * c.width + c.first) * w && s.item == c.width * w,
    ensures
        s.constant + s.item * i + s.element * e == ({
            let own = if shared {
                c.row as int
            } else {
                c.row + i
            };
            start + (own * c.width + c.first + e) * w
        }),
{
    let (row, width, first) = (c.row as int, c.width as int, c.first as int);
    if shared {
        lemma_mul_basics(width);
        lemma_mul_is_distributive_add_other_way(w, first, e);
        assert(s.element * e == e * w) by {
            if c.count == 1 {
                lemma_mul_basics(s.element as int);
                lemma_mul_basics(w);
            } else {
                lemma_mul_is_commutative(w, e);
            }
        }
        assert(s.item * i == 0) by {
            lemma_mul_basics(s.item as int);
            lemma_mul_basics(i);
        }
    } else {
        let (before, own) = (row * width + first, i * width);
        lemma_mul_is_distributive_add_other_way(width, row, i);
        assert((row + i) * width + first + e == before + (own + e));
        lemma_mul_is_distributive_add_other_way(w, before, own + e);
        lemma_mul_is_distributive_add_other_way(w, own, e);
        lemma_mul_is_associative(i, width, w);
        lemma_mul_is_commutative(i, width * w);
        assert(s.element * e == e * w) by {
            if c.count == 1 {
                lemma_mul_basics(s.element as int);
                lemma_mul_basics(w);
            } else {
                lemma_mul_is_commutative(w, e);
            }
        }
    }
}

/// Such a view has one member an item.
pub(crate) proof fn lemma_one_member(view: View, m: Mem, args: Args, i: int)
    ensures
        member_count(m, args, as_port(view), i) == 1,
{
    lemma_no_pin();
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// A sum without words is its variables.
proof fn lemma_no_words(a: Affine, m: Mem, args: Args, pt: Point)
    requires
        a.words.len() == 0,
        eval_linear(args, pt, a.linear) is Some,
    ensures
        eval_affine(m, args, pt, a) == eval_linear(args, pt, a.linear),
{
    reveal_with_fuel(sum_words, 1);
}

/// The numbers of the view are at these steps, which are the run's: row by row, or for all items.
spec fn steps_are(v: ViewWire, s: ViewSteps, c: Columns, shared: bool, start: int) -> bool {
    let w = v.cells@[0].width as int;
    &&& v.cells@[0].offset.words@.len() == 0 && w > 0
    &&& forall|args: Args, pt: Point|
        pt.len() == 3 && pt[1] == 0 ==> #[trigger] eval_linear(
            args,
            pt,
            read_linear(v.cells@[0].offset.linear),
        ) == Some(stepped(s, pt))
    &&& c.count != 1 ==> s.element == w
    &&& shared ==> c.row == 0 && s.constant == start + c.first * w && (s.item == 0 || forall|
        args: Args,
        pt: Point,
    | #[trigger]
        eval_linear(args, pt, read_linear(v.bounds@[0])) == Some(1int))
    &&& !shared ==> s.constant == start + (c.row * c.width + c.first) * w && s.item == c.width * w
}

/// A view whose numbers are at these steps stands in the run.
proof fn lemma_reads(v: ViewWire, s: ViewSteps, c: Columns, shared: bool, start: int)
    requires
        is_plain(v, c.count as int) && v.guards@.len() == 0,
        steps_are(v, s, c, shared, start),
    ensures
        reads_columns(read_view(v), c, shared, start),
{
    let view = read_view(v);
    let p = as_port(view);
    lemma_view_parts(v);
    lemma_no_pin();
    assert forall|m: Mem, args: Args, i: int| #[trigger] member_count(m, args, p, i) == 1 by {
        lemma_one_member(view, m, args, i);
    }
    assert forall|rd: crate::meaning::border::ByteReading, e: Element|
        (rd.codec)(e) == view.codec && width(e)
            == view.cells[0].dtype.width implies #[trigger] stands_in(
        p,
        rd,
        run_of_columns(view, c, shared, e, start),
    ) by {
        let at = run_of_columns(view, c, shared, e, start);
        assert forall|m: Mem, args: Args, i: int, x: int|
            0 <= x < at.count && in_items(
                view,
                args,
                point_of(i, x),
            ) implies #[trigger] eval_affine(m, args, point_of(i, x), view.cells[0].offset) == Some(
            at.array.start + number_at(at, i, x) * width(at.array.element),
        ) by {
            lemma_read_place(v, s, (c, shared, start), m, args, (i, x));
        }
        reveal(stands_in);
    }
    reveal(reads_columns);
}

/// The byte of number `of.1` of item `of.0`.
proof fn lemma_read_place(
    v: ViewWire,
    s: ViewSteps,
    run: (Columns, bool, int),
    m: Mem,
    args: Args,
    of: (int, int),
)
    requires
        steps_are(v, s, run.0, run.1, run.2) && 0 <= of.1 < run.0.count,
        in_items(read_view(v), args, point_of(of.0, of.1)),
        v.cells@.len() == 1 && v.bounds@.len() == 3,
    ensures
        eval_affine(m, args, point_of(of.0, of.1), read_view(v).cells[0].offset) == Some(
            ({
                let own = if run.1 {
                    run.0.row as int
                } else {
                    run.0.row + of.0
                };
                run.2 + (own * run.0.width + run.0.first + of.1) * v.cells@[0].width
            }),
        ),
{
    let (c, shared, start) = run;
    let (i, x, pt) = (of.0, of.1, point_of(of.0, of.1));
    let offset = read_view(v).cells[0].offset;
    lemma_view_parts(v);
    assert(offset == read_affine(v.cells@[0].offset));
    assert(pt.len() == 3 && pt[0] == i && pt[1] == 0 && pt[2] == x);
    assert(eval_linear(args, pt, offset.linear) == Some(stepped(s, pt)));
    lemma_no_words(offset, m, args, pt);
    if shared && s.item != 0 {
        assert(eval_linear(args, pt, read_linear(v.bounds@[0])) == Some(1int));
        assert(i == 0);
    }
    lemma_place(s, c, shared, v.cells@[0].width as int, i, x, start);
}

/// The numbers that the one item of a view reads are a row of it, of any width.
pub(crate) proof fn lemma_one_item(
    v: ViewWire,
    items: LinearWire,
    at: Columns,
    width: u64,
    start: int,
)
    requires
        counts_items(read_view(v), read_linear(items)),
        forall|args: Args, pt: Point| #[trigger]
            eval_linear(args, pt, read_linear(items)) == Some(1int),
        reads_columns(read_view(v), at, true, start) && at.row == 0 && at.width == 0,
    ensures
        reads_columns(read_view(v), Columns { width, ..at }, false, start),
{
    let (view, c) = (read_view(v), Columns { width, ..at });
    reveal(reads_columns);
    reveal(counts_items);
    assert forall|rd: crate::meaning::border::ByteReading, e: Element|
        (rd.codec)(e) == view.codec && crate::meaning::num::width(e)
            == view.cells[0].dtype.width implies #[trigger] stands_in(
        as_port(view),
        rd,
        run_of_columns(view, c, false, e, start),
    ) by {
        let (all, own) = (
            run_of_columns(view, at, true, e, start),
            run_of_columns(view, c, false, e, start),
        );
        assert(stands_in(as_port(view), rd, all));
        reveal(stands_in);
        assert forall|args: Args, i: int, x: int| #[trigger]
            in_items(view, args, point_of(i, x)) implies number_at(own, i, x) == number_at(
            all,
            i,
            x,
        ) by {
            let pt = point_of(i, x);
            assert(eval_linear(args, pt, view.bounds[0]) is Some && 0 <= pt[0]);
            assert(eval_linear(args, pt, read_linear(items)) == Some(1int));
            assert(pt[0] == i && i == 0);
            lemma_mul_basics(width as int);
            lemma_mul_basics(0int);
        }
    }
}

} // verus!
