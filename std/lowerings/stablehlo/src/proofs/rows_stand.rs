//! **Where a row of a step stands** (`rows_stand`): which request it is of, and at which position
//! of that request, found out of the step's two tables by plain operations.
//!
//! The rows of a step are its requests' rows, one request behind the other, and `starts` says where
//! each request's begin. So the request of row `t` is how many requests end at or before it. And
//! the request's last row stands at its last position, so row `t` is as far before the length as it
//! is before the end of its request's rows.
//!
//! It is said by the values of the two tables alone, for each run in which they are numbers and the
//! starts do not fall. Of a row that is no request's nothing is said.
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Fold, Order, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    fronts::sums::lemma_folded_ints, greedy::lemma_row_folded, picked::lemma_row_taken, rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::sum_among;
use vstd::prelude::*;

verus! {

/// The first row of each request, and behind the last one's the number of rows, on chip `c`: each
/// is a number, and none is below the one before it.
#[verifier::opaque]
pub open spec fn starts_rise(starts: HloValue, c: int, requests: int) -> bool {
    &&& forall|q: int| 0 <= q <= requests ==> (#[trigger] index_at(starts, c, q)) is Int
    &&& forall|q: int|
        0 <= q < requests ==> (#[trigger] index_at(starts, c, q))->Int_0 <= index_at(
            starts,
            c,
            q + 1,
        )->Int_0
}

/// Row `t` is one of request `r` by the starts, and the request's length is a number that has room
/// for its rows of this step.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn stands_in_request(
    (starts, lens): (HloValue, HloValue),
    c: int,
    (t, r): (int, int),
) -> bool {
    let (from, to) = (index_at(starts, c, r)->Int_0, index_at(starts, c, r + 1)->Int_0);
    &&& from <= t < to
    &&& index_at(lens, c, r) matches HloNum::Int(n) && to - from <= n <= i32::MAX
}

/// **The text finds each row's request and its position there.**
#[verifier::opaque]
pub open spec fn rows_stand(
    (starts, lens): (HloMeaning, HloMeaning),
    (request, own): (HloMeaning, HloMeaning),
    (rows, requests): (int, int),
) -> bool {
    forall|w: RunStart, c: int, t: int, r: int|
        #![trigger index_at(request(w), c, t), index_at(starts(w), c, r)]
        starts_rise(starts(w), c, requests) && 0 <= t < rows && 0 <= r < requests
            && stands_in_request((starts(w), lens(w)), c, (t, r)) ==> index_at(request(w), c, t)
            == HloNum::Int(r) && index_at(own(w), c, t) == HloNum::Int(
            index_at(lens(w), c, r)->Int_0 - index_at(starts(w), c, r + 1)->Int_0 + t,
        )
}

// ---------------------------------------------------------------- The text
/// The values that the text makes on its way.
pub ghost struct StandSteps {
    /// `[requests]`: where each request's rows end.
    pub ends: HloMeaning,
    /// `[rows, requests]`: 1 where the request ends at or before the row, else 0.
    pub over: HloMeaning,
    /// `[rows]`: the request of each row.
    pub request: HloMeaning,
    /// `[rows]`: the length of that request.
    pub len: HloMeaning,
    /// `[rows]`: where its rows end.
    pub end: HloMeaning,
    /// `[rows]`: the row's own position.
    pub own: HloMeaning,
}

/// A line of so many whole numbers.
// verus-lint: allow(no-new-open-spec): a type by name, which the lines of the text share
pub open spec fn line_of_i32(n: u64) -> Ty {
    Ty { element: Element::I32, shape: seq![n] }
}

/// A square of whole numbers, or of truth values.
// verus-lint: allow(no-new-open-spec): a type by name, which the lines of the text share
pub open spec fn square_of(e: Element, rows: u64, requests: u64) -> Ty {
    Ty { element: e, shape: seq![rows, requests] }
}

/// **The lines of the text**, each by its operation.
#[verifier::opaque]
pub open spec fn stands_by_lines(
    s: StandSteps,
    (starts, lens): (HloMeaning, HloMeaning),
    (rows, requests): (u64, u64),
) -> bool {
    let (row, square) = (line_of_i32(rows), square_of(Element::I32, rows, requests));
    let truths = square_of(Element::Bool, rows, requests);
    &&& typed_as(starts, line_of_i32((requests + 1) as u64)) && typed_as(
        lens,
        line_of_i32(requests),
    )
    &&& s.ends == means::slice(seq![1u64], starts, line_of_i32(requests))
    &&& s.over == means::convert(
        means::compare(
            Order::Le,
            means::broadcast(seq![1usize], s.ends, square),
            means::iota(0, square),
            truths,
        ),
        square,
    )
    &&& s.request == means::reduce(Fold::Add, seq![1usize], s.over, row)
    &&& s.len == means::take_rows(lens, s.request, row)
    &&& s.end == means::take_rows(s.ends, s.request, row)
    &&& s.own == means::binary(
        BinaryOperation::Add,
        means::binary(BinaryOperation::Subtract, s.len, s.end, row),
        means::iota(0, row),
        row,
    )
}

/// The end of a request is the start of the next.
proof fn lemma_end_of(
    s: StandSteps,
    (starts, lens): (HloMeaning, HloMeaning),
    (rows, requests): (u64, u64),
    (w, c, q): (RunStart, int, int),
)
    requires
        stands_by_lines(s, (starts, lens), (rows, requests)),
    ensures
        index_at((s.ends)(w), c, q) == index_at(starts(w), c, q + 1),
        (s.ends)(w).ty == line_of_i32(requests),
{
    reveal(stands_by_lines);
    let i = seq![q];
    assert(Seq::new(i.len(), |d: int| i[d] + seq![1u64][d]) =~= seq![q + 1]);
}

/// Whether request `q` ends at or before row `t`, as the number that is counted.
proof fn lemma_over(
    s: StandSteps,
    (starts, lens): (HloMeaning, HloMeaning),
    (rows, requests): (u64, u64),
    (w, c): (RunStart, int),
    (t, q): (int, int),
)
    requires
        stands_by_lines(s, (starts, lens), (rows, requests)),
        0 <= t < rows <= i32::MAX && index_at(starts(w), c, q + 1) is Int,
    ensures
        cell((s.over)(w), c, t, q) == HloNum::Int(
            if index_at(starts(w), c, q + 1)->Int_0 <= t {
                1
            } else {
                0
            },
        ),
        (s.over)(w).ty == square_of(Element::I32, rows, requests),
{
    lemma_end_of(s, (starts, lens), (rows, requests), (w, c, q));
    reveal(stands_by_lines);
    let i = seq![t, q];
    assert(Seq::new(1, |d: int| i[seq![1usize][d] as int]) =~= seq![q]);
    reveal(converted);
    reveal(compared);
}

/// Of requests whose ends do not fall, those that end at or before a row of request `r` are the `r`
/// before it.
pub(crate) proof fn lemma_those_before(p: spec_fn(int) -> bool, r: int, n: int)
    requires
        0 <= r && 0 <= n,
        forall|q: int| 0 <= q < n ==> (#[trigger] p(q) <==> q < r),
    ensures
        sum_among(p, |q: int| 1int, n) == if n <= r {
            n
        } else {
            r
        },
    decreases n,
{
    if n > 0 {
        lemma_those_before(p, r, n - 1);
        assert(p(n - 1) <==> n - 1 < r);
    }
}

/// The starts do not fall over any stretch.
proof fn lemma_rises(starts: HloValue, c: int, requests: int, (a, b): (int, int))
    requires
        starts_rise(starts, c, requests) && 0 <= a <= b <= requests,
    ensures
        index_at(starts, c, a) is Int && index_at(starts, c, b) is Int,
        index_at(starts, c, a)->Int_0 <= index_at(starts, c, b)->Int_0,
    decreases b - a,
{
    reveal(starts_rise);
    if a < b {
        lemma_rises(starts, c, requests, (a, b - 1));
        assert(index_at(starts, c, b - 1)->Int_0 <= index_at(starts, c, b)->Int_0);
    }
}

/// **How many requests end at or before a row of request `r`: `r`.** `over` has 1 for each that
/// does and 0 for each other, whatever operations made it.
pub(crate) proof fn lemma_counted_before(
    over: HloMeaning,
    starts: HloValue,
    (rows, requests): (u64, u64),
    (w, c): (RunStart, int),
    (t, r): (int, int),
)
    requires
        rows <= i32::MAX && requests <= i32::MAX && 0 <= t < rows && 0 <= r < requests,
        over(w).ty.shape == seq![rows, requests] && starts_rise(starts, c, requests as int),
        index_at(starts, c, r)->Int_0 <= t < index_at(starts, c, r + 1)->Int_0,
        forall|q: int|
            0 <= q < requests && index_at(starts, c, q + 1) is Int ==> #[trigger] cell(
                over(w),
                c,
                t,
                q,
            ) == HloNum::Int(
                if index_at(starts, c, q + 1)->Int_0 <= t {
                    1
                } else {
                    0
                },
            ),
    ensures
        index_at(means::reduce(Fold::Add, seq![1usize], over, line_of_i32(rows))(w), c, t)
            == HloNum::Int(r),
{
    let ends = |q: int| index_at(starts, c, q + 1)->Int_0;
    let p = |q: int| ends(q) <= t;
    let one = |q: int| 1int;
    let g = |q: int| cell(over(w), c, t, q);
    assert forall|q: int| 0 <= q < requests implies #[trigger] g(q) == HloNum::Int(
        if p(q) {
            one(q)
        } else {
            0
        },
    ) by {
        lemma_rises(starts, c, requests as int, (q + 1, q + 1));
        assert(cell(over(w), c, t, q) == g(q));
    }
    assert forall|q: int| 0 <= q < requests implies (#[trigger] p(q) <==> q < r) by {
        if q < r {
            lemma_rises(starts, c, requests as int, (q + 1, r));
        } else {
            lemma_rises(starts, c, requests as int, (r + 1, q + 1));
        }
    }
    lemma_those_before(p, r, requests as int);
    lemma_folded_ints(Element::I32, g, p, one, requests as int);
    lemma_row_folded(Fold::Add, over, line_of_i32(rows), (rows, requests), w, (c, t));
}

/// **The request of a row.**
proof fn lemma_request(
    s: StandSteps,
    (starts, lens): (HloMeaning, HloMeaning),
    (rows, requests): (u64, u64),
    (w, c): (RunStart, int),
    (t, r): (int, int),
)
    requires
        stands_by_lines(s, (starts, lens), (rows, requests)) && rows <= i32::MAX && requests
            <= i32::MAX,
        starts_rise(starts(w), c, requests as int) && 0 <= t < rows && 0 <= r < requests,
        index_at(starts(w), c, r)->Int_0 <= t < index_at(starts(w), c, r + 1)->Int_0,
    ensures
        index_at((s.request)(w), c, t) == HloNum::Int(r),
{
    assert forall|q: int|
        0 <= q < requests && index_at(starts(w), c, q + 1) is Int implies #[trigger] cell(
        (s.over)(w),
        c,
        t,
        q,
    ) == HloNum::Int(
        if index_at(starts(w), c, q + 1)->Int_0 <= t {
            1
        } else {
            0
        },
    ) by {
        lemma_over(s, (starts, lens), (rows, requests), (w, c), (t, q));
    }
    lemma_rises(starts(w), c, requests as int, (1, 1));
    lemma_over(s, (starts, lens), (rows, requests), (w, c), (t, 0));
    assert(s.request == means::reduce(Fold::Add, seq![1usize], s.over, line_of_i32(rows))) by {
        reveal(stands_by_lines);
    }
    lemma_counted_before(s.over, starts(w), (rows, requests), (w, c), (t, r));
}

/// What a table has at the request of a row.
proof fn lemma_of_its_request(
    x: HloMeaning,
    s: StandSteps,
    (rows, requests): (u64, u64),
    (w, c): (RunStart, int),
    (t, r): (int, int),
)
    requires
        x(w).ty == line_of_i32(requests) && 0 <= r < requests,
        (s.request)(w).ty == line_of_i32(rows) && index_at((s.request)(w), c, t) == HloNum::Int(r),
    ensures
        index_at(means::take_rows(x, s.request, line_of_i32(rows))(w), c, t) == index_at(
            x(w),
            c,
            r,
        ),
{
    let none = Seq::<int>::empty();
    lemma_row_taken(w, x(w), (s.request)(w), line_of_i32(rows), c, t, none);
    assert(seq![t] + none =~= seq![t] && seq![r] + none =~= seq![r]);
}

/// **A text of these lines finds where each row stands.**
pub(crate) proof fn lemma_rows_stand(
    s: StandSteps,
    (starts, lens): (HloMeaning, HloMeaning),
    (rows, requests): (u64, u64),
)
    requires
        stands_by_lines(s, (starts, lens), (rows, requests)) && rows <= i32::MAX && requests
            <= i32::MAX,
    ensures
        rows_stand((starts, lens), (s.request, s.own), (rows as int, requests as int)),
{
    assert forall|w: RunStart, c: int, t: int, r: int|
        #![trigger index_at((s.request)(w), c, t), index_at(starts(w), c, r)]
        starts_rise(starts(w), c, requests as int) && 0 <= t < rows && 0 <= r < requests
            && stands_in_request((starts(w), lens(w)), c, (t, r)) implies index_at(
        (s.request)(w),
        c,
        t,
    ) == HloNum::Int(r) && index_at((s.own)(w), c, t) == HloNum::Int(
        index_at(lens(w), c, r)->Int_0 - index_at(starts(w), c, r + 1)->Int_0 + t,
    ) by {
        lemma_request(s, (starts, lens), (rows, requests), (w, c), (t, r));
        lemma_end_of(s, (starts, lens), (rows, requests), (w, c, r));
        lemma_rises(starts(w), c, requests as int, (r, r + 1));
        reveal(stands_by_lines);
        assert(lens(w).ty == line_of_i32(requests)) by {
            reveal(typed_as);
        }
        assert((s.request)(w).ty == line_of_i32(rows)) by {
            reveal(reduce);
        }
        lemma_of_its_request(lens, s, (rows, requests), (w, c), (t, r));
        lemma_of_its_request(s.ends, s, (rows, requests), (w, c), (t, r));
        reveal(two);
        reveal(two_integers);
        reveal(converted);
    }
    reveal(rows_stand);
}

} // verus!
