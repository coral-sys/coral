//! **What is believed of the attentions with key heads, a window and a scale of their own holds too
//! of what they give whatever is not known** ([`super::unknown_filled`]): one lemma for each
//! statement, `lemma_attends_windowed_known`, `lemma_stores_windowed_known` and
//! `lemma_attends_windowed_behind_known`.
//!
//! It is [`super::attention_fillings`] for these kernels, and rests on it: the tables, the places
//! and a row's query are the same there. What is new is a request that is whole in every key head
//! at each of its listed positions, those before a row's window too, so what a row sees is the same
//! for all operands that fill these.
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attention::PagedCall,
    attention_fillings::*,
    attention_stores::{lemma_same_tables, StoringCall},
    attention_windowed::*,
    attention_windowed_stores::*,
    unknown_filled::*,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_pos_is_pos, lemma_mod_bound, lemma_multiply_divide_lt},
    mul::{lemma_mul_is_commutative, lemma_mul_nonnegative},
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One call fills another
/// Call `b` is call `a` with its unknown elements filled in, by the same window and scale.
spec fn windowed_filled(a: WindowedCall, b: WindowedCall) -> bool {
    &&& call_filled(a.call, b.call)
    &&& a.kv_heads == b.kv_heads && a.window == b.window && a.divisor == b.divisor
}

/// One key or value of a request that is whole.
proof fn lemma_same_kept(
    (a, b): (WindowedCall, WindowedCall),
    (v, w): (RunStart, RunStart),
    live: int,
    (t, r): (int, int),
    (half, j): (int, int),
    (g, e): (int, int),
)
    requires
        windowed_filled(a, b) && a.call.tables_right(live) && a.call.is_row_of(t, r),
        a.request_whole(v, r) && v.decode == w.decode && 0 < a.call.z.page,
        0 <= half < 2 && 0 <= j < a.call.len(r) && 0 <= g < a.kv_heads && 0 <= e < a.call.z.dim,
    ensures
        a.kept(v, (r, half), j, (g, e)) is Real,
        b.kept(w, (r, half), j, (g, e)) == a.kept(v, (r, half), j, (g, e)),
{
    let (c, d) = (a.call, b.call);
    lemma_filled_tables(c, d, live);
    lemma_position_listed(c, live, (t, r), j);
    let page = c.listed(r, j / c.z.page);
    assert(d.listed(r, j / c.z.page) == page);
    let at = seq![page, j % c.z.page, half, g, e];
    assert(a.kept(v, (r, half), j, (g, e)) is Real) by {
        reveal(WindowedCall::request_whole);
    }
    assert(!((c.xs[1].at)(c.chip, at) is Unknown)) by {
        reveal(rebitten);
    }
    assert((d.xs[1].at)(d.chip, at) == (c.xs[1].at)(c.chip, at)) by {
        reveal(fills);
        reveal(tables_shaped);
    }
}

/// What a row sees is the same: the same positions, and the same numbers at each.
proof fn lemma_same_seen(
    (a, b): (WindowedCall, WindowedCall),
    (v, w): (RunStart, RunStart),
    live: int,
    (t, r): (int, int),
    half: int,
)
    requires
        windowed_filled(a, b) && a.call.tables_right(live) && a.call.is_row_of(t, r),
        a.request_whole(v, r) && v.decode == w.decode && 0 < a.call.z.page,
        0 < a.call.z.dim && 0 <= a.kv_heads && 0 <= a.window && 0 <= half < 2,
        b.call.position(t, r) == a.call.position(t, r),
        0 <= a.call.position(t, r) < a.call.len(r),
    ensures
        b.sees(w, (t, r), half) == a.sees(v, (t, r), half),
{
    let (p, q) = (b.sees(w, (t, r), half), a.sees(v, (t, r), half));
    let (first, dim) = (a.sees_from(t, r), a.call.z.dim);
    assert(b.sees_from(t, r) == first && 0 <= first);
    assert(p.len() == q.len());
    assert forall|j: int| 0 <= j < p.len() implies p[j] == q[j] by {
        assert(0 <= first + j <= a.call.position(t, r));
        let (m, n) = (p[j], q[j]);
        lemma_mul_nonnegative(a.kv_heads, dim);
        assert(a.call.z == b.call.z && m.len() == n.len() && n.len() == (a.kv_heads * dim) as nat);
        assert forall|x: int| 0 <= x < m.len() implies #[trigger] m[x] == n[x] by {
            lemma_div_pos_is_pos(x, dim);
            lemma_mul_is_commutative(a.kv_heads, dim);
            lemma_multiply_divide_lt(x, dim, a.kv_heads);
            lemma_mod_bound(x, dim);
            lemma_same_kept((a, b), (v, w), live, (t, r), (half, first + j), (x / dim, x % dim));
        }
        assert(m =~= n);
    }
    assert(p =~= q);
}

/// **What the operator gives a row is the same**, where its query and its request are known.
proof fn lemma_same_attended(
    (a, b): (WindowedCall, WindowedCall),
    (v, w): (RunStart, RunStart),
    live: int,
    (t, r): (int, int),
)
    requires
        windowed_filled(a, b) && a.call.tables_right(live) && a.call.is_row_of(t, r),
        a.call.query_known(t) && a.request_whole(v, r) && v.decode == w.decode,
        0 < a.call.z.page && 0 < a.call.z.heads && 0 < a.call.z.dim && 0 <= a.window,
        0 <= a.kv_heads,
    ensures
        b.call.tables_right(live) && b.call.is_row_of(t, r) && b.call.query_known(t),
        b.request_whole(w, r) && b.attended(w, t, r) == a.attended(v, t, r),
{
    lemma_filled_query(a.call, b.call, live, (t, r));
    assert(b.request_whole(w, r)) by {
        reveal(WindowedCall::request_whole);
        assert forall|half: int, j: int, g: int, e: int|
            0 <= half < 2 && 0 <= j < b.call.len(r) && 0 <= g < b.kv_heads && 0 <= e
                < b.call.z.dim implies (#[trigger] b.kept(w, (r, half), j, (g, e))) is Real by {
            lemma_same_kept((a, b), (v, w), live, (t, r), (half, j), (g, e));
        }
    }
    lemma_same_seen((a, b), (v, w), live, (t, r), 0);
    lemma_same_seen((a, b), (v, w), live, (t, r), 1);
    assert(b.words() == a.words());
}

// ---------------------------------------------------------------- The kernel that reads
/// The shapes that such an attention's types give.
proof fn lemma_windowed_shaped(call: PinnedCall, a: WindowedCall)
    requires
        is_windowed(call, a) && a.typed(call),
    ensures
        tables_shaped(a.call) && a.call.xs.len() == 5 && 0 <= a.window && 0 <= a.kv_heads,
        0 < a.call.z.page && 0 < a.call.z.heads && 0 < a.call.z.dim,
{
    reveal(is_windowed);
    reveal(WindowedCall::typed);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    let (xs, z) = (a.call.xs, a.call.z);
    assert(shapes.len() == 5);
    assert(xs[2].ty == call.inputs@[2].spec() && xs[3].ty == call.inputs@[3].spec() && xs[4].ty
        == call.inputs@[4].spec());
    let (pages, lens, starts) = (xs[2].ty.shape, xs[3].ty.shape, xs[4].ty.shape);
    assert(shapes[2] == of(pages) && shapes[3] == of(lens) && shapes[4] == of(starts));
    assert(of(pages).len() == 2 && of(pages)[0] == z.requests && of(pages)[1] == z.listed);
    assert(of(lens).len() == 1 && of(lens)[0] == z.requests);
    assert(of(starts).len() == 1 && of(starts)[0] == z.requests + 1);
    reveal(tables_shaped);
}

/// **The first statement**: the kernel that reads the pool.
pub proof fn lemma_attends_windowed_known(w: RunStart, call: PinnedCall)
    requires
        kernel_attends_windowed(w, call),
    ensures
        kernel_attends_windowed(knowing(w), call),
{
    let (v, k) = (knowing(w), call.kernel());
    assert forall|x: WindowedCall, live: int, t: int, r: int, h: int, e: int|
        #![trigger x.call.tables_right(live), x.call.is_row_of(t, r), x.call.given(v, k, t, h, e), x.window, x.divisor, x.kv_heads]
        v.exact && is_windowed(call, x) && x.typed(call) && 0 <= x.call.chip < v.chips
            && x.call.tables_right(live) && x.call.is_row_of(t, r) && x.call.query_known(t)
            && x.request_whole(v, r) && 0 <= h < x.call.z.heads && 0 <= e
            < x.call.z.dim implies x.call.given(v, k, t, h, e) == HloNum::Real(
        x.attended(v, t, r)->0[h * x.call.z.dim + e],
    ) by {
        let said = HloNum::Real(x.attended(v, t, r)->0[h * x.call.z.dim + e]);
        let at = (x.call.chip, seq![t, h, e]);
        lemma_windowed_shaped(call, x);
        assert forall|more: Seq<HloValue>| fills(more, x.call.xs) implies #[trigger] (w.kernels)(
            k,
            more,
            0,
        )(at.0, at.1) == said by {
            let y = WindowedCall { call: PagedCall { xs: more, ..x.call }, ..x };
            assert(is_windowed(call, y)) by {
                reveal(is_windowed);
            }
            assert(y.typed(call)) by {
                reveal(WindowedCall::typed);
                reveal(fills);
                assert forall|i: int| 0 <= i < more.len() implies (#[trigger] more[i]).ty
                    == call.inputs@[i].spec() by {
                    assert(more[i].ty == x.call.xs[i].ty);
                }
            }
            lemma_same_attended((x, y), (v, w), live, (t, r));
            assert(y.call.given(w, k, t, h, e) == said) by {
                reveal(kernel_attends_windowed);
                assert(y.window == x.window && y.divisor == x.divisor && y.kv_heads == x.kv_heads);
            }
        }
        lemma_has_a_number(x.call, t, x.call.xs);
        lemma_known_says(w.kernels, k, x.call.xs, 0, at, said);
    }
    reveal(kernel_attends_windowed);
}

// ---------------------------------------------------------------- The kernel that stores
/// The storing call with its unknown elements filled in.
spec fn with_filled(x: WindowedStoring, more: Seq<HloValue>) -> WindowedStoring {
    WindowedStoring { call: storing_filled(x.call, more), ..x }
}

/// The shapes that such a storing kernel's types give.
proof fn lemma_windowed_storing_shaped(call: PinnedCall, x: WindowedStoring)
    requires
        is_windowed_storing(call, x) && x.call.typed(call),
    ensures
        tables_shaped(x.call.before()) && x.call.xs.len() == 7 && 0 <= x.window,
        0 <= x.kv_heads,
        0 < x.call.z.page && 0 < x.call.z.heads && 0 < x.call.z.dim,
        forall|i: HloIndex| #[trigger]
            inside(x.call.xs[3].ty.shape, i) ==> i.len() == 5 && 0 <= i[2] < 2,
{
    reveal(is_windowed_storing);
    reveal(StoringCall::typed);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    let (xs, z) = (x.call.xs, x.call.z);
    assert(shapes.len() == 7);
    assert(xs[3].ty == call.inputs@[3].spec() && xs[4].ty == call.inputs@[4].spec() && xs[5].ty
        == call.inputs@[5].spec() && xs[6].ty == call.inputs@[6].spec());
    let (pool, pages) = (xs[3].ty.shape, xs[4].ty.shape);
    let (lens, starts) = (xs[5].ty.shape, xs[6].ty.shape);
    assert(shapes[3] == of(pool) && shapes[4] == of(pages) && shapes[5] == of(lens) && shapes[6]
        == of(starts));
    assert(of(pool).len() == 5 && of(pool)[2] == 2);
    assert(of(pages).len() == 2 && of(pages)[0] == z.requests && of(pages)[1] == z.listed);
    assert(of(lens).len() == 1 && of(lens)[0] == z.requests);
    assert(of(starts).len() == 1 && of(starts)[0] == z.requests + 1);
    assert(pool.len() == 5 && pool[2] == 2);
    assert forall|i: HloIndex| #[trigger] inside(pool, i) implies i.len() == 5 && 0 <= i[2] < 2 by {
        reveal(inside);
    }
    reveal(tables_shaped);
}

/// The filled call may be spoken of as this one may, and its rows go to the same places.
proof fn lemma_filled_may_store(
    w: RunStart,
    call: PinnedCall,
    x: WindowedStoring,
    more: Seq<HloValue>,
    live: int,
)
    requires
        may_store_windowed(x, knowing(w), call, live) && fills(more, x.call.xs),
    ensures
        ({
            let y = with_filled(x, more);
            &&& may_store_windowed(y, w, call, live) && y.call.xs[3].ty == x.call.xs[3].ty
            &&& call_filled(x.call.before(), y.call.before())
            &&& forall|t: int, r: int| #[trigger]
                y.call.before().is_row_of(t, r) == x.call.before().is_row_of(t, r)
            &&& forall|t: int, r: int, i: HloIndex| #[trigger]
                y.call.is_at(t, r, i) == x.call.is_at(t, r, i)
            &&& x.call.no_place_was_there() ==> y.call.no_place_was_there()
        }),
{
    let y = with_filled(x, more);
    let (a, b) = (x.call.before(), y.call.before());
    lemma_windowed_storing_shaped(call, x);
    lemma_storing_filled(call, x.call, more, live);
    lemma_filled_tables(a, b, live);
    assert(is_windowed_storing(call, y)) by {
        reveal(is_windowed_storing);
    }
    assert(y.rows_in_window()) by {
        reveal(WindowedStoring::rows_in_window);
        if y.window > 0 {
            assert forall|r: int| 0 <= r < b.z.requests implies #[trigger] b.start(r + 1) - b.start(
                r,
            ) <= y.window by {
                assert(b.start(r) == a.start(r) && b.start(r + 1) == a.start(r + 1));
                assert(a.start(r + 1) - a.start(r) <= x.window);
            }
        }
    }
    assert forall|t: int, r: int, i: HloIndex| #[trigger]
        y.call.is_at(t, r, i) == x.call.is_at(t, r, i) by {
        assert(b.is_row_of(t, r) == a.is_row_of(t, r));
        if a.is_row_of(t, r) {
            assert(y.call.place_of_row(t, r) == x.call.place_of_row(t, r));
        }
    }
}

/// Where no row has the place, the element that was there is handed on.
proof fn lemma_keeps_known(w: RunStart, call: PinnedCall)
    requires
        windowed_keeps_the_rest(w, call),
    ensures
        windowed_keeps_the_rest(knowing(w), call),
{
    let (v, k) = (knowing(w), call.kernel());
    reveal(windowed_keeps_the_rest);
    assert forall|x: WindowedStoring, live: int, i: HloIndex|
        #![trigger x.call.before().tables_right(live), x.call.left(v, k, i), x.rows_in_window()]
        may_store_windowed(x, v, call, live) && inside(x.call.xs[3].ty.shape, i) && (forall|
            t: int,
            r: int,
        |
            !#[trigger] x.call.is_at(t, r, i)) implies x.call.left(v, k, i) == (x.call.xs[3].at)(
        x.call.chip,
        i,
    ) by {
        let (xs, chip) = (x.call.xs, x.call.chip);
        lemma_windowed_storing_shaped(call, x);
        assert forall|more: Seq<HloValue>| fills(more, xs) implies #[trigger] (w.kernels)(
            k,
            more,
            1,
        )(chip, i) == (more[3].at)(chip, i) by {
            let y = with_filled(x, more);
            lemma_filled_may_store(w, call, x, more, live);
            assert forall|t: int, r: int| !#[trigger] y.call.is_at(t, r, i) by {
                assert(!x.call.is_at(t, r, i));
            }
            assert(y.call.before().tables_right(live) && y.rows_in_window());
            assert(y.call.left(w, k, i) == (y.call.xs[3].at)(y.call.chip, i));
        }
        lemma_handed_on(w.kernels, k, xs, 1, (chip, i), (3, chip, i));
    }
}

/// At the place of a row whose number is known the kernel leaves that number.
proof fn lemma_stores_numbers_known(w: RunStart, call: PinnedCall)
    requires
        windowed_stores_numbers(w, call),
    ensures
        windowed_stores_numbers(knowing(w), call),
{
    let (v, k) = (knowing(w), call.kernel());
    reveal(windowed_stores_numbers);
    assert forall|x: WindowedStoring, live: int, i: HloIndex, t: int, r: int|
        #![trigger x.call.before().tables_right(live), x.call.left(v, k, i), x.call.is_at(t, r, i), x.rows_in_window()]
        may_store_windowed(x, v, call, live) && inside(x.call.xs[3].ty.shape, i) && x.call.is_at(
            t,
            r,
            i,
        ) implies (x.new_number(i[2], t, (i[3], i[4])) matches HloNum::Real(n) ==> x.call.left(
        v,
        k,
        i,
    ) == HloNum::Held(Element::Bf16, n)) by {
        let (xs, chip) = (x.call.xs, x.call.chip);
        lemma_windowed_storing_shaped(call, x);
        assert(0 <= i[2] < 2);
        if let HloNum::Real(n) = x.new_number(i[2], t, (i[3], i[4])) {
            let said = HloNum::Held(Element::Bf16, n);
            assert forall|more: Seq<HloValue>| fills(more, xs) implies #[trigger] (w.kernels)(
                k,
                more,
                1,
            )(chip, i) == said by {
                let y = with_filled(x, more);
                lemma_filled_may_store(w, call, x, more, live);
                assert(y.call.is_at(t, r, i) == x.call.is_at(t, r, i));
                assert(y.new_number(i[2], t, (i[3], i[4])) == HloNum::Real(n)) by {
                    reveal(fills);
                }
                assert(y.call.before().tables_right(live) && y.rows_in_window());
                assert(y.call.left(w, k, i) == said);
            }
            assert(!only_integers(xs)) by {
                reveal(only_integers);
                assert((xs[1 + i[2]].at)(chip, seq![t, i[3], i[4]]) is Real);
            }
            lemma_known_says(w.kernels, k, xs, 1, (chip, i), said);
        }
    }
}

/// **The second statement**: the kernel that stores the step's rows, both halves of it.
pub proof fn lemma_stores_windowed_known(w: RunStart, call: PinnedCall)
    requires
        kernel_stores_windowed(w, call),
    ensures
        kernel_stores_windowed(knowing(w), call),
{
    lemma_keeps_known(w, call);
    lemma_stores_numbers_known(w, call);
}

/// The query of a row is the same over whichever pool.
proof fn lemma_query_over(x: StoringCall, (a, b): (HloValue, HloValue), t: int)
    requires
        x.over(a).query_known(t),
    ensures
        x.over(b).query_known(t),
{
    reveal(PagedCall::query_known);
    assert forall|n: int| 0 <= n < x.z.heads * x.z.dim implies (#[trigger] x.over(b).asked(
        t,
        n,
    )) is Real by {
        assert(x.over(a).asked(t, n) is Real);
    }
}

/// **The third statement**: the rows of that kernel, over the pool as it leaves it.
pub proof fn lemma_attends_windowed_behind_known(w: RunStart, call: PinnedCall)
    requires
        kernel_attends_windowed_behind(w, call),
    ensures
        kernel_attends_windowed_behind(knowing(w), call),
{
    let (v, k) = (knowing(w), call.kernel());
    assert forall|x: WindowedStoring, live: int, t: int, r: int, h: int, e: int|
        #![trigger x.call.before().tables_right(live), x.call.before().is_row_of(t, r), x.call.given(v, k, t, h, e), x.rows_in_window()]
        v.exact && may_store_windowed(x, v, call, live) && x.call.no_place_was_there()
            && x.call.before().is_row_of(t, r) && x.call.before().query_known(t) && x.behind(
            v,
            k,
        ).request_whole(v, r) && 0 <= h < x.call.z.heads && 0 <= e
            < x.call.z.dim implies x.call.given(v, k, t, h, e) == HloNum::Real(
        x.behind(v, k).attended(v, t, r)->0[h * x.call.z.dim + e],
    ) by {
        let a = x.behind(v, k);
        let said = HloNum::Real(a.attended(v, t, r)->0[h * x.call.z.dim + e]);
        let (xs, at) = (x.call.xs, (x.call.chip, seq![t, h, e]));
        lemma_windowed_storing_shaped(call, x);
        lemma_same_tables(x.call, xs[3], a.call.xs[1], live);
        assert(a.call.is_row_of(t, r)) by {
            let c = x.call.before();
            assert(a.call.start(r) == c.start(r) && a.call.start(r + 1) == c.start(r + 1));
        }
        lemma_query_over(x.call, (xs[3], a.call.xs[1]), t);
        assert forall|more: Seq<HloValue>| fills(more, xs) implies #[trigger] (w.kernels)(
            k,
            more,
            0,
        )(at.0, at.1) == said by {
            let y = with_filled(x, more);
            let b = y.behind(w, k);
            lemma_filled_may_store(w, call, x, more, live);
            lemma_behind_filled(w, call, x.call, more, live);
            lemma_same_attended((a, b), (v, w), live, (t, r));
            assert(y.call.before().is_row_of(t, r) == x.call.before().is_row_of(t, r));
            lemma_query_over(y.call, (b.call.xs[1], y.call.xs[3]), t);
            assert(y.call.before().tables_right(live) && y.rows_in_window());
            assert(y.call.given(w, k, t, h, e) == said) by {
                reveal(kernel_attends_windowed_behind);
            }
        }
        lemma_has_a_number(x.call.before(), t, xs);
        lemma_known_says(w.kernels, k, xs, 0, at, said);
    }
    reveal(kernel_attends_windowed_behind);
}

} // verus!
