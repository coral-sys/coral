//! **What is believed of the pinned attentions holds too of what they give whatever is not known**
//! ([`super::unknown_filled`]): one lemma for each statement, `lemma_attends_known`,
//! `lemma_stores_known` and `lemma_attends_behind_known`.
//!
//! A statement speaks of a kernel only where the operands that it uses are known: the tables are
//! integers, a row's query is numbers, a request is whole. Operands that fill these are the same
//! there (`lemma_filled_call`), so the kernel gives one result for all of them. Where it hands an
//! element of the pool on, known or not, that element stays what it is (`lemma_handed_on`).
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::is_listed_with, PinnedCall};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{attention::*, attention_stores::*, unknown_filled::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_pos_is_pos, lemma_multiply_divide_lt},
    mul::{lemma_mul_is_commutative, lemma_mul_strictly_positive},
};
use vstd::prelude::*;

verus! {

/// The same run, with what the kernels give whatever is not known in the place of the kernels.
// verus-lint: allow(no-new-open-spec): a name for the run of the statements below
pub open spec fn knowing(w: RunStart) -> RunStart {
    RunStart { kernels: known_of(w.kernels), ..w }
}

// ---------------------------------------------------------------- One call fills another
/// The tables have the shapes that their sizes say.
#[verifier::opaque]
pub(crate) open spec fn tables_shaped(a: PagedCall) -> bool {
    let of = |j: int| a.xs[j].ty.shape;
    &&& a.xs.len() == 5
    &&& of(2).len() == 2 && of(2)[0] == a.z.requests && of(2)[1] == a.z.listed
    &&& of(3).len() == 1 && of(3)[0] == a.z.requests
    &&& of(4).len() == 1 && of(4)[0] == a.z.requests + 1
}

/// Call `b` is call `a` with its unknown elements filled in.
pub(crate) open spec fn call_filled(a: PagedCall, b: PagedCall) -> bool {
    fills(b.xs, a.xs) && a.z == b.z && a.chip == b.chip && tables_shaped(a)
}

/// Its tables are the same, for they are known.
pub(crate) proof fn lemma_filled_tables(a: PagedCall, b: PagedCall, live: int)
    requires
        call_filled(a, b) && a.tables_right(live),
    ensures
        b.tables_right(live),
        forall|r: int| 0 <= r <= a.z.requests ==> #[trigger] b.start(r) == a.start(r),
        forall|r: int| 0 <= r < a.z.requests ==> #[trigger] b.len(r) == a.len(r),
        forall|r: int, p: int|
            0 <= r < a.z.requests && 0 <= p < a.z.listed ==> #[trigger] b.listed(r, p) == a.listed(
                r,
                p,
            ),
{
    reveal(PagedCall::tables_right);
    reveal(tables_shaped);
    assert forall|table: int, i: HloIndex|
        2 <= table < 5 && inside(a.xs[table].ty.shape, i) implies #[trigger] b.entry(table, i)
        == a.entry(table, i) by {
        lemma_same_word(a, b, table, i);
    }
    assert forall|r: int| 0 <= r <= a.z.requests implies #[trigger] b.start(r) == a.start(r) by {
        assert(inside(a.xs[4].ty.shape, seq![r])) by {
            reveal(inside);
        }
        assert(b.entry(4, seq![r]) == a.entry(4, seq![r]));
    }
    assert forall|r: int| 0 <= r < a.z.requests implies #[trigger] b.len(r) == a.len(r) by {
        assert(inside(a.xs[3].ty.shape, seq![r])) by {
            reveal(inside);
        }
        assert(b.entry(3, seq![r]) == a.entry(3, seq![r]));
    }
    assert forall|r: int, p: int|
        0 <= r < a.z.requests && 0 <= p < a.z.listed implies #[trigger] b.listed(r, p) == a.listed(
        r,
        p,
    ) by {
        assert(inside(a.xs[2].ty.shape, seq![r, p])) by {
            reveal(inside);
        }
        assert(b.entry(2, seq![r, p]) == a.entry(2, seq![r, p]));
    }
    assert(b.tables_known()) by {
        reveal(PagedCall::tables_known);
        assert forall|table: int, i: HloIndex|
            2 <= table < 5 && inside(b.xs[table].ty.shape, i) implies (#[trigger] (b.xs[table].at)(
            b.chip,
            i,
        )) is Int by {
            assert(b.xs[table].ty == a.xs[table].ty) by {
                reveal(fills);
            }
            lemma_same_word(a, b, table, i);
        }
    }
    assert(b.rows_by_request(live)) by {
        reveal(PagedCall::rows_by_request);
        assert forall|r: int| 0 <= r < b.z.requests implies 0 <= #[trigger] b.start(r) <= b.start(
            r + 1,
        ) by {
            assert(0 <= a.start(r) <= a.start(r + 1));
        }
    }
    assert(b.lengths_right()) by {
        reveal(PagedCall::lengths_right);
        assert forall|r: int| 0 <= r < b.z.requests implies b.start(r + 1) - b.start(r) <= (
        #[trigger] b.len(r)) <= b.z.listed * b.z.page by {
            assert(a.start(r + 1) - a.start(r) <= a.len(r));
        }
    }
    assert(b.pages_right()) by {
        reveal(PagedCall::pages_right);
        assert forall|r: int, p: int| 0 <= r < b.z.requests && 0 <= p < b.z.listed implies 0
            <= #[trigger] b.listed(r, p) < b.z.pages by {
            assert(b.listed(r, p) == a.listed(r, p));
        }
    }
}

/// One word of a table.
proof fn lemma_same_word(a: PagedCall, b: PagedCall, table: int, i: HloIndex)
    requires
        call_filled(a, b) && a.tables_known(),
        2 <= table < 5 && inside(a.xs[table].ty.shape, i),
    ensures
        (b.xs[table].at)(b.chip, i) == (a.xs[table].at)(a.chip, i),
        (a.xs[table].at)(a.chip, i) is Int,
{
    reveal(tables_shaped);
    assert((a.xs[table].at)(a.chip, i) is Int) by {
        reveal(PagedCall::tables_known);
    }
    reveal(fills);
}

/// The position of a row is on a page that its request's list names.
pub(crate) proof fn lemma_position_listed(a: PagedCall, live: int, (t, r): (int, int), j: int)
    requires
        a.tables_right(live) && a.is_row_of(t, r) && 0 <= j < a.len(r) && 0 < a.z.page,
    ensures
        0 <= j / a.z.page < a.z.listed,
{
    reveal(PagedCall::tables_right);
    reveal(PagedCall::lengths_right);
    assert(j < a.z.listed * a.z.page);
    lemma_mul_is_commutative(a.z.listed, a.z.page);
    lemma_multiply_divide_lt(j, a.z.page, a.z.listed);
    lemma_div_pos_is_pos(j, a.z.page);
}

/// One key or value of a request that is whole.
proof fn lemma_same_kept(
    (a, b): (PagedCall, PagedCall),
    (v, w): (RunStart, RunStart),
    live: int,
    (t, r): (int, int),
    (half, j, e): (int, int, int),
)
    requires
        call_filled(a, b) && a.tables_right(live) && a.is_row_of(t, r),
        a.request_whole(v, r) && v.decode == w.decode && 0 < a.z.page,
        0 <= half < 2 && 0 <= j < a.len(r) && 0 <= e < a.z.dim,
    ensures
        a.kept(v, r, half, j, e) is Real,
        b.kept(w, r, half, j, e) == a.kept(v, r, half, j, e),
{
    lemma_filled_tables(a, b, live);
    lemma_position_listed(a, live, (t, r), j);
    let page = a.listed(r, j / a.z.page);
    assert(b.listed(r, j / a.z.page) == page);
    let at = seq![page, j % a.z.page, 0, half, e];
    assert(a.kept(v, r, half, j, e) is Real) by {
        reveal(PagedCall::request_whole);
    }
    assert(!((a.xs[1].at)(a.chip, at) is Unknown)) by {
        reveal(rebitten);
    }
    assert((b.xs[1].at)(b.chip, at) == (a.xs[1].at)(a.chip, at)) by {
        reveal(fills);
        reveal(tables_shaped);
    }
}

/// **A row's query is the same**, where it is known, and the row stands at the same position.
pub(crate) proof fn lemma_filled_query(a: PagedCall, b: PagedCall, live: int, (t, r): (int, int))
    requires
        call_filled(a, b) && a.tables_right(live) && a.is_row_of(t, r) && a.query_known(t),
        0 < a.z.heads && 0 < a.z.dim,
    ensures
        b.tables_right(live) && b.is_row_of(t, r) && b.query_known(t),
        b.len(r) == a.len(r) && 0 <= a.position(t, r) < a.len(r),
        b.position(t, r) == a.position(t, r) && b.query(t) == a.query(t),
{
    lemma_filled_tables(a, b, live);
    let n = a.z.heads * a.z.dim;
    lemma_mul_strictly_positive(a.z.heads, a.z.dim);
    lemma_row_position(a, live, (t, r));
    assert(b.start(r) == a.start(r) && b.start(r + 1) == a.start(r + 1));
    assert(b.position(t, r) == a.position(t, r)) by {
        assert(b.len(r) == a.len(r) && b.start(r + 1) == a.start(r + 1));
    }
    assert forall|x: int| 0 <= x < n implies #[trigger] b.asked(t, x) == a.asked(t, x) && a.asked(
        t,
        x,
    ) is Real by {
        reveal(PagedCall::query_known);
        assert(a.asked(t, x) is Real);
        reveal(fills);
        reveal(tables_shaped);
    }
    assert(b.query_known(t)) by {
        reveal(PagedCall::query_known);
    }
    assert(b.query(t) =~= a.query(t));
}

/// **What the operator gives a row is the same**, where its query and its request are known.
proof fn lemma_filled_call(
    (a, b): (PagedCall, PagedCall),
    (v, w): (RunStart, RunStart),
    live: int,
    (t, r): (int, int),
)
    requires
        call_filled(a, b) && a.tables_right(live) && a.is_row_of(t, r) && a.query_known(t),
        a.request_whole(v, r) && v.decode == w.decode && 0 < a.z.page,
        0 < a.z.heads && 0 < a.z.dim,
    ensures
        b.tables_right(live) && b.is_row_of(t, r) && b.query_known(t) && b.request_whole(w, r),
        b.attended(w, t, r) == a.attended(v, t, r),
{
    lemma_filled_query(a, b, live, (t, r));
    assert(b.request_whole(w, r)) by {
        reveal(PagedCall::request_whole);
        assert forall|half: int, j: int, e: int|
            0 <= half < 2 && 0 <= j < b.len(r) && 0 <= e < b.z.dim implies (#[trigger] b.kept(
            w,
            r,
            half,
            j,
            e,
        )) is Real by {
            lemma_same_kept((a, b), (v, w), live, (t, r), (half, j, e));
        }
    }
    assert forall|half: int| 0 <= half < 2 implies #[trigger] b.sees(w, t, r, half) == a.sees(
        v,
        t,
        r,
        half,
    ) by {
        let (p, q) = (b.sees(w, t, r, half), a.sees(v, t, r, half));
        assert(p.len() == q.len());
        assert forall|j: int| 0 <= j < p.len() implies p[j] == q[j] by {
            assert(j < a.len(r));
            assert forall|e: int| 0 <= e < a.z.dim implies p[j][e] == q[j][e] by {
                lemma_same_kept((a, b), (v, w), live, (t, r), (half, j, e));
            }
            assert(p[j] =~= q[j]);
        }
        assert(p =~= q);
    }
}

/// A row with a query of numbers has a number among its operands.
pub(crate) proof fn lemma_has_a_number(a: PagedCall, t: int, xs: Seq<HloValue>)
    requires
        a.query_known(t) && 0 < a.z.heads && 0 < a.z.dim && a.xs.len() > 0 && xs.len() > 0,
        xs[0] == a.xs[0],
    ensures
        !only_integers(xs),
{
    lemma_mul_strictly_positive(a.z.heads, a.z.dim);
    assert(a.asked(t, 0) is Real) by {
        reveal(PagedCall::query_known);
    }
    reveal(only_integers);
    assert((xs[0].at)(a.chip, seq![t, 0int / a.z.dim, 0int % a.z.dim]) is Real);
}

// ---------------------------------------------------------------- The kernel that reads
/// The shapes that an attention's types give.
proof fn lemma_reading_shaped(call: PinnedCall, a: PagedCall)
    requires
        is_attention(call, a.z) && a.xs.len() == call.inputs@.len(),
        forall|i: int| 0 <= i < a.xs.len() ==> (#[trigger] a.xs[i]).ty == call.inputs@[i].spec(),
    ensures
        tables_shaped(a) && a.xs.len() == 5 && 0 < a.z.page && 0 < a.z.heads && 0 < a.z.dim,
{
    reveal(is_attention);
    let shapes = Seq::new(call.inputs@.len(), |i: int| call.inputs@[i].spec().shape);
    let of = shapes.map_values(|s: Seq<u64>| s.map_values(|n: u64| n as int));
    assert(of.len() == 5 && of[2] == seq![a.z.requests, a.z.listed] && of[3] == seq![a.z.requests]
        && of[4] == seq![a.z.requests + 1]);
    assert forall|i: int| 0 <= i < 5 implies a.xs[i].ty.shape == #[trigger] shapes[i]
        && a.xs[i].ty.shape.map_values(|n: u64| n as int) == of[i] by {
        assert(a.xs[i].ty == call.inputs@[i].spec());
    }
    assert(shapes[2] == a.xs[2].ty.shape && shapes[3] == a.xs[3].ty.shape && shapes[4]
        == a.xs[4].ty.shape);
    let int_of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    assert(int_of(a.xs[2].ty.shape).len() == 2 && int_of(a.xs[2].ty.shape)[0] == a.z.requests
        && int_of(a.xs[2].ty.shape)[1] == a.z.listed);
    assert(int_of(a.xs[3].ty.shape).len() == 1 && int_of(a.xs[3].ty.shape)[0] == a.z.requests);
    assert(int_of(a.xs[4].ty.shape).len() == 1 && int_of(a.xs[4].ty.shape)[0] == a.z.requests + 1);
    reveal(tables_shaped);
}

/// **The first statement**: the kernel that reads the pool.
pub proof fn lemma_attends_known(w: RunStart, call: PinnedCall)
    requires
        kernel_attends(w, call),
    ensures
        kernel_attends(knowing(w), call),
{
    let (v, k) = (knowing(w), call.kernel());
    assert forall|x: PagedCall, live: int, t: int, r: int, h: int, e: int|
        #![trigger x.tables_right(live), x.is_row_of(t, r), x.given(v, k, t, h, e)]
        v.exact && is_listed_with(k, x.z.dim) && is_attention(call, x.z) && 0 <= x.chip < v.chips
            && x.xs.len() == call.inputs@.len() && (forall|i: int|
            0 <= i < x.xs.len() ==> (#[trigger] x.xs[i]).ty == call.inputs@[i].spec())
            && x.tables_right(live) && x.is_row_of(t, r) && x.query_known(t) && x.request_whole(
            v,
            r,
        ) && 0 <= h < x.z.heads && 0 <= e < x.z.dim implies x.given(v, k, t, h, e) == HloNum::Real(
        x.attended(v, t, r)->0[h * x.z.dim + e],
    ) by {
        let said = HloNum::Real(x.attended(v, t, r)->0[h * x.z.dim + e]);
        let at = (x.chip, seq![t, h, e]);
        lemma_reading_shaped(call, x);
        assert forall|more: Seq<HloValue>| fills(more, x.xs) implies #[trigger] (w.kernels)(
            k,
            more,
            0,
        )(at.0, at.1) == said by {
            let y = PagedCall { xs: more, ..x };
            lemma_filled_call((x, y), (v, w), live, (t, r));
            assert forall|i: int| 0 <= i < y.xs.len() implies (#[trigger] y.xs[i]).ty
                == call.inputs@[i].spec() by {
                reveal(fills);
                assert(more[i].ty == x.xs[i].ty);
            }
            assert(y.xs.len() == x.xs.len()) by {
                reveal(fills);
            }
            assert(y.given(w, k, t, h, e) == said) by {
                reveal(kernel_attends);
            }
        }
        lemma_has_a_number(x, t, x.xs);
        lemma_known_says(w.kernels, k, x.xs, 0, at, said);
    }
    reveal(kernel_attends);
}

// ---------------------------------------------------------------- The kernel that stores
/// The storing call with its unknown elements filled in.
pub(crate) open spec fn storing_filled(x: StoringCall, more: Seq<HloValue>) -> StoringCall {
    StoringCall { xs: more, ..x }
}

/// The shapes that a storing kernel's types give.
proof fn lemma_storing_shaped(call: PinnedCall, x: StoringCall, pool: HloValue)
    requires
        is_storing(call, x.z) && x.typed(call),
    ensures
        tables_shaped(x.over(pool)) && x.xs.len() == 7,
        0 < x.z.page && 0 < x.z.heads && 0 < x.z.dim,
        forall|i: HloIndex| #[trigger]
            inside(x.xs[3].ty.shape, i) ==> i.len() == 5 && 0 <= i[3] < 2,
{
    reveal(is_storing);
    reveal(StoringCall::typed);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    assert(shapes.len() == 7);
    assert(x.xs[3].ty == call.inputs@[3].spec() && x.xs[4].ty == call.inputs@[4].spec()
        && x.xs[5].ty == call.inputs@[5].spec() && x.xs[6].ty == call.inputs@[6].spec());
    assert(shapes[3] == of(x.xs[3].ty.shape) && shapes[4] == of(x.xs[4].ty.shape) && shapes[5]
        == of(x.xs[5].ty.shape) && shapes[6] == of(x.xs[6].ty.shape));
    assert(of(x.xs[3].ty.shape).len() == 5 && of(x.xs[3].ty.shape)[3] == 2);
    assert(of(x.xs[4].ty.shape).len() == 2 && of(x.xs[4].ty.shape)[0] == x.z.requests && of(
        x.xs[4].ty.shape,
    )[1] == x.z.listed);
    assert(of(x.xs[5].ty.shape).len() == 1 && of(x.xs[5].ty.shape)[0] == x.z.requests);
    assert(of(x.xs[6].ty.shape).len() == 1 && of(x.xs[6].ty.shape)[0] == x.z.requests + 1);
    let s = x.xs[3].ty.shape;
    assert(s.len() == 5 && s[3] == 2);
    assert forall|i: HloIndex| #[trigger] inside(s, i) implies i.len() == 5 && 0 <= i[3] < 2 by {
        reveal(inside);
    }
    reveal(tables_shaped);
}

/// Its places are the same, for they come from the tables.
pub(crate) proof fn lemma_storing_filled(
    call: PinnedCall,
    x: StoringCall,
    more: Seq<HloValue>,
    live: int,
)
    requires
        x.typed(call) && x.before().tables_right(live),
        tables_shaped(x.before()) && x.xs.len() == 7 && 0 < x.z.page,
        fills(more, x.xs),
    ensures
        ({
            let y = storing_filled(x, more);
            &&& call_filled(x.before(), y.before()) && y.typed(call) && y.before().tables_right(
                live,
            ) && y.xs[3].ty == x.xs[3].ty
            &&& forall|t: int, r: int| #[trigger]
                y.before().is_row_of(t, r) == x.before().is_row_of(t, r)
            &&& forall|t: int, r: int| #[trigger]
                x.before().is_row_of(t, r) ==> y.place_of_row(t, r) == x.place_of_row(t, r)
            &&& x.no_place_twice() ==> y.no_place_twice()
            &&& x.no_place_was_there() ==> y.no_place_was_there()
        }),
{
    let y = storing_filled(x, more);
    let (a, b) = (x.before(), y.before());
    assert(more.len() == x.xs.len() && (forall|j: int|
        0 <= j < x.xs.len() ==> (#[trigger] more[j]).ty == x.xs[j].ty)) by {
        reveal(fills);
    }
    assert(y.typed(call)) by {
        reveal(StoringCall::typed);
    }
    assert forall|c: int, i: HloIndex| #[trigger]
        (x.xs[3].at)(c, i) is Unknown || (more[3].at)(c, i) == (x.xs[3].at)(c, i) by {
        reveal(fills);
    }
    lemma_fills_over(x, more, x.xs[3], more[3]);
    lemma_filled_tables(a, b, live);
    assert forall|t: int, r: int| #[trigger] b.is_row_of(t, r) == a.is_row_of(t, r) by {
        if 0 <= r < a.z.requests {
            assert(b.start(r) == a.start(r) && b.start(r + 1) == a.start(r + 1));
        }
    }
    assert forall|t: int, r: int| #[trigger] a.is_row_of(t, r) implies y.place_of_row(t, r)
        == x.place_of_row(t, r) by {
        lemma_row_position(a, live, (t, r));
        lemma_position_listed(a, live, (t, r), a.position(t, r));
        assert(b.start(r + 1) == a.start(r + 1) && b.len(r) == a.len(r));
        assert(b.listed(r, a.position(t, r) / a.z.page) == a.listed(
            r,
            a.position(t, r) / a.z.page,
        ));
    }
    if x.no_place_twice() {
        reveal(StoringCall::no_place_twice);
        assert forall|t: int, r: int, u: int, s: int|
            #![trigger y.place_of_row(t, r), y.place_of_row(u, s)]
            b.is_row_of(t, r) && b.is_row_of(u, s) && t != u implies y.place_of_row(t, r)
            != y.place_of_row(u, s) by {
            assert(a.is_row_of(t, r) && a.is_row_of(u, s));
            assert(x.place_of_row(t, r) != x.place_of_row(u, s));
        }
    }
    if x.no_place_was_there() {
        lemma_no_place_was_there(x, y, live);
    }
}

/// A row stands at a position of its request.
pub(crate) proof fn lemma_row_position(a: PagedCall, live: int, (t, r): (int, int))
    requires
        a.tables_right(live) && a.is_row_of(t, r),
    ensures
        0 <= a.position(t, r) < a.len(r),
{
    reveal(PagedCall::tables_right);
    reveal(PagedCall::lengths_right);
    assert(a.start(r + 1) - a.start(r) <= a.len(r));
}

/// No row goes where a request had a position, by the filled tables too.
proof fn lemma_no_place_was_there(x: StoringCall, y: StoringCall, live: int)
    requires
        x.no_place_was_there() && x.before().tables_right(live) && 0 < x.z.page,
        call_filled(x.before(), y.before()) && y.z == x.z,
        forall|t: int, r: int| #[trigger] y.before().is_row_of(t, r) == x.before().is_row_of(t, r),
        forall|t: int, r: int| #[trigger]
            x.before().is_row_of(t, r) ==> y.place_of_row(t, r) == x.place_of_row(t, r),
    ensures
        y.no_place_was_there(),
{
    let (a, b) = (x.before(), y.before());
    lemma_filled_tables(a, b, live);
    reveal(StoringCall::no_place_was_there);
    assert forall|t: int, r: int, s: int, j: int|
        #![trigger y.place_of_row(t, r), y.place(s, j)]
        b.is_row_of(t, r) && 0 <= s < y.z.requests && b.start(s) < b.start(s + 1) && 0 <= j < y.had(
            s,
        ) implies y.place_of_row(t, r) != y.place(s, j) by {
        assert(a.is_row_of(t, r));
        assert(b.start(s) == a.start(s) && b.start(s + 1) == a.start(s + 1) && b.len(s) == a.len(
            s,
        ));
        assert(a.is_row_of(a.start(s), s));
        lemma_row_position(a, live, (a.start(s), s));
        assert(y.had(s) == x.had(s) && j < a.len(s));
        lemma_position_listed(a, live, (a.start(s), s), j);
        assert(b.listed(s, j / x.z.page) == a.listed(s, j / x.z.page));
        assert(y.place(s, j) == x.place(s, j));
        assert(x.place_of_row(t, r) != x.place(s, j));
    }
}

/// The reading calls over two pools of which one fills the other.
pub(crate) proof fn lemma_fills_over(
    x: StoringCall,
    more: Seq<HloValue>,
    pool: HloValue,
    other: HloValue,
)
    requires
        fills(more, x.xs) && x.xs.len() == 7 && other.ty == pool.ty,
        forall|c: int, i: HloIndex| #[trigger]
            (pool.at)(c, i) is Unknown || (other.at)(c, i) == (pool.at)(c, i),
    ensures
        fills(storing_filled(x, more).over(other).xs, x.over(pool).xs),
{
    let (p, q) = (x.over(pool).xs, storing_filled(x, more).over(other).xs);
    reveal(fills);
    assert forall|j: int| 0 <= j < p.len() implies (#[trigger] q[j]).ty == p[j].ty by {
        assert(more[0].ty == x.xs[0].ty && more[4].ty == x.xs[4].ty && more[5].ty == x.xs[5].ty
            && more[6].ty == x.xs[6].ty);
        assert(j == 0 || j == 1 || j == 2 || j == 3 || j == 4);
    }
    assert forall|j: int, c: int, i: HloIndex|
        0 <= j < p.len() && !((p[j].at)(c, i) is Unknown) implies #[trigger] (q[j].at)(c, i) == (
    p[j].at)(c, i) by {
        assert(j == 0 || j == 1 || j == 2 || j == 3 || j == 4);
        assert((more[0].at)(c, i) == (more[0].at)(c, i) && (more[4].at)(c, i) == (more[4].at)(c, i)
            && (more[5].at)(c, i) == (more[5].at)(c, i) && (more[6].at)(c, i) == (more[6].at)(
            c,
            i,
        ));
    }
}

/// Where no row has the place, the element that was there is handed on.
proof fn lemma_keeps_known(w: RunStart, call: PinnedCall)
    requires
        kernel_keeps_the_rest(w, call),
    ensures
        kernel_keeps_the_rest(knowing(w), call),
{
    let (v, k) = (knowing(w), call.kernel());
    reveal(kernel_keeps_the_rest);
    assert forall|x: StoringCall, live: int, i: HloIndex|
        #![trigger x.before().tables_right(live), x.left(v, k, i)]
        may_store(x, v, call, live, i) && (forall|t: int, r: int|
            !#[trigger] x.is_at(t, r, i)) implies x.left(v, k, i) == (x.xs[3].at)(x.chip, i) by {
        lemma_storing_shaped(call, x, x.xs[3]);
        assert forall|more: Seq<HloValue>| fills(more, x.xs) implies #[trigger] (w.kernels)(
            k,
            more,
            1,
        )(x.chip, i) == (more[3].at)(x.chip, i) by {
            let y = storing_filled(x, more);
            lemma_storing_filled(call, x, more, live);
            assert(may_store(y, w, call, live, i));
            assert forall|t: int, r: int| !#[trigger] y.is_at(t, r, i) by {
                assert(!x.is_at(t, r, i));
                assert(y.before().is_row_of(t, r) == x.before().is_row_of(t, r));
            }
            assert(y.before().tables_right(live));
            assert(y.left(w, k, i) == (y.xs[3].at)(y.chip, i));
        }
        lemma_handed_on(w.kernels, k, x.xs, 1, (x.chip, i), (3, x.chip, i));
    }
}

/// At the place of a row whose number is known the kernel leaves that number.
proof fn lemma_stores_numbers_known(w: RunStart, call: PinnedCall)
    requires
        kernel_stores_numbers(w, call),
    ensures
        kernel_stores_numbers(knowing(w), call),
{
    let (v, k) = (knowing(w), call.kernel());
    reveal(kernel_stores_numbers);
    assert forall|x: StoringCall, live: int, i: HloIndex, t: int, r: int|
        #![trigger x.before().tables_right(live), x.left(v, k, i), x.is_at(t, r, i)]
        may_store(x, v, call, live, i) && x.is_at(t, r, i) implies (x.new_number(
        i[3],
        t,
        i[4],
    ) matches HloNum::Real(n) ==> x.left(v, k, i) == HloNum::Held(Element::Bf16, n)) by {
        lemma_storing_shaped(call, x, x.xs[3]);
        assert(0 <= i[3] < 2);
        if let HloNum::Real(n) = x.new_number(i[3], t, i[4]) {
            let said = HloNum::Held(Element::Bf16, n);
            assert forall|more: Seq<HloValue>| fills(more, x.xs) implies #[trigger] (w.kernels)(
                k,
                more,
                1,
            )(x.chip, i) == said by {
                let y = storing_filled(x, more);
                lemma_storing_filled(call, x, more, live);
                assert(may_store(y, w, call, live, i));
                assert(y.before().is_row_of(t, r) == x.before().is_row_of(t, r));
                assert(y.is_at(t, r, i));
                assert(y.new_number(i[3], t, i[4]) == HloNum::Real(n)) by {
                    reveal(fills);
                }
                assert(y.before().tables_right(live));
                assert(y.left(w, k, i) == said);
            }
            assert(!only_integers(x.xs)) by {
                reveal(only_integers);
                assert((x.xs[1 + i[3]].at)(x.chip, seq![t, 0, i[4]]) is Real);
            }
            lemma_known_says(w.kernels, k, x.xs, 1, (x.chip, i), said);
        }
    }
}

/// **The second statement**: the kernel that stores the step's rows, both halves of it.
pub proof fn lemma_stores_known(w: RunStart, call: PinnedCall)
    requires
        kernel_stores(w, call),
    ensures
        kernel_stores(knowing(w), call),
{
    lemma_keeps_known(w, call);
    lemma_stores_numbers_known(w, call);
}

/// What it leaves in the pool goes along, so the reading call behind the filled operands fills
/// that behind these.
pub(crate) proof fn lemma_behind_filled(
    w: RunStart,
    call: PinnedCall,
    x: StoringCall,
    more: Seq<HloValue>,
    live: int,
)
    requires
        x.before().tables_right(live) && tables_shaped(x.before()) && x.xs.len() == 7,
        fills(more, x.xs),
    ensures
        ({
            let (a, b) = (
                x.behind(knowing(w), call.kernel()),
                storing_filled(x, more).behind(w, call.kernel()),
            );
            call_filled(a, b) && a.tables_right(live)
        }),
{
    let (v, k) = (knowing(w), call.kernel());
    let (a, b) = (x.behind(v, k), storing_filled(x, more).behind(w, k));
    let (pool, other) = (a.xs[1], b.xs[1]);
    assert(tables_shaped(x.over(pool))) by {
        reveal(tables_shaped);
    }
    assert(more[3].ty == x.xs[3].ty) by {
        reveal(fills);
    }
    assert forall|c: int, i: HloIndex| #[trigger]
        (pool.at)(c, i) is Unknown || (other.at)(c, i) == (pool.at)(c, i) by {
        lemma_kernel_goes_along(w.kernels, k, (more, x.xs), 1, (c, i));
    }
    lemma_fills_over(x, more, pool, other);
    lemma_same_tables(x, x.xs[3], pool, live);
}

/// **The third statement**: the rows of that kernel, over the pool as it leaves it.
pub proof fn lemma_attends_behind_known(w: RunStart, call: PinnedCall)
    requires
        kernel_attends_behind(w, call),
    ensures
        kernel_attends_behind(knowing(w), call),
{
    let (v, k) = (knowing(w), call.kernel());
    assert forall|x: StoringCall, live: int, t: int, r: int, h: int, e: int|
        #![trigger x.before().tables_right(live), x.before().is_row_of(t, r), x.given(v, k, t, h, e)]
        v.exact && is_listed_with(k, x.z.dim) && is_storing(call, x.z) && x.typed(call) && 0
            <= x.chip < v.chips && x.before().tables_right(live) && x.no_place_twice()
            && x.no_place_was_there() && x.before().is_row_of(t, r) && x.before().query_known(t)
            && x.behind(v, k).request_whole(v, r) && 0 <= h < x.z.heads && 0 <= e
            < x.z.dim implies x.given(v, k, t, h, e) == HloNum::Real(
        x.behind(v, k).attended(v, t, r)->0[h * x.z.dim + e],
    ) by {
        let a = x.behind(v, k);
        let said = HloNum::Real(a.attended(v, t, r)->0[h * x.z.dim + e]);
        let at = (x.chip, seq![t, h, e]);
        lemma_storing_shaped(call, x, x.xs[3]);
        lemma_same_tables(x, x.xs[3], a.xs[1], live);
        assert(a.is_row_of(t, r)) by {
            assert(a.start(r) == x.before().start(r) && a.start(r + 1) == x.before().start(r + 1));
        }
        assert(a.query_known(t)) by {
            reveal(PagedCall::query_known);
            assert forall|n: int| 0 <= n < a.z.heads * a.z.dim implies (#[trigger] a.asked(
                t,
                n,
            )) is Real by {
                assert(x.before().asked(t, n) is Real);
            }
        }
        assert forall|more: Seq<HloValue>| fills(more, x.xs) implies #[trigger] (w.kernels)(
            k,
            more,
            0,
        )(at.0, at.1) == said by {
            let y = storing_filled(x, more);
            let b = y.behind(w, k);
            lemma_storing_filled(call, x, more, live);
            lemma_behind_filled(w, call, x, more, live);
            lemma_filled_call((a, b), (v, w), live, (t, r));
            assert(y.before().is_row_of(t, r) == x.before().is_row_of(t, r));
            assert(y.before().query_known(t)) by {
                reveal(PagedCall::query_known);
                assert forall|n: int| 0 <= n < b.z.heads * b.z.dim implies (
                #[trigger] y.before().asked(t, n)) is Real by {
                    assert(b.asked(t, n) is Real);
                }
            }
            assert(y.before().tables_right(live));
            assert(y.given(w, k, t, h, e) == said) by {
                reveal(kernel_attends_behind);
            }
        }
        lemma_has_a_number(x.before(), t, x.xs);
        lemma_known_says(w.kernels, k, x.xs, 0, at, said);
    }
    reveal(kernel_attends_behind);
}

} // verus!
