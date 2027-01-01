//! **What is believed of a windowed attention that also stores says something of each listed text**
//! (`the_statements_speak_of_a_window`), as [`super::windowed_says`] has it of those that only
//! read. Here is a step that meets all premises of both statements, for any call of a listed text
//! whose types have room for it: one request of one position more than the window, and one row, its
//! last, whose key and value are 2 at each number. The kernel stores them at the row's place. The
//! row sees them and all other positions but the first; that one holds a 1 where the others hold a
//! 0. The kernel's result is the operator's value of what the row sees, and the operator has a
//! value there.
#[cfg(verus_keep_ghost)]
use super::windowed_says::lemma_a_row_has_a_value;
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloElements, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attention::*, attention_stores::*, attention_windowed::*, attention_windowed_stores::*,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{lemma_mul_basics, lemma_mul_is_commutative},
};
use vstd::prelude::*;

verus! {

/// The operands: queries of zeros; new keys and values of twos; a pool that has a 1 at the first
/// place of its first page and a 0 at each other; entry `p` of each request's list is page `p`;
/// request 0 has `long` positions and row 0, and no other request has any.
spec fn operands(call: PinnedCall, long: int) -> Seq<HloValue> {
    let of = |i: int, at: HloElements| HloValue { ty: call.inputs@[i].spec(), at };
    seq![
        of(0, |c: int, i: HloIndex| HloNum::Real(0real)),
        of(1, |c: int, i: HloIndex| HloNum::Real(2real)),
        of(2, |c: int, i: HloIndex| HloNum::Real(2real)),
        of(
            3,
            |c: int, i: HloIndex|
                HloNum::Held(
                    Element::Bf16,
                    if i[0] == 0 && i[1] == 0 {
                        1real
                    } else {
                        0real
                    },
                ),
        ),
        of(4, |c: int, i: HloIndex| HloNum::Int(i[1])),
        of(
            5,
            |c: int, i: HloIndex|
                HloNum::Int(
                    if i[0] == 0 {
                        long
                    } else {
                        0
                    },
                ),
        ),
        of(
            6,
            |c: int, i: HloIndex|
                HloNum::Int(
                    if i[0] == 0 {
                        0
                    } else {
                        1
                    },
                ),
        ),
    ]
}

/// The call of these operands, by the sizes, the window and the divisor of `x`.
spec fn the_step(call: PinnedCall, x: WindowedStoring) -> WindowedStoring {
    WindowedStoring {
        call: StoringCall { z: x.call.z, xs: operands(call, x.window + 1), chip: 0 },
        ..x
    }
}

/// The types have room for it.
spec fn has_room(x: WindowedStoring) -> bool {
    let z = x.call.z;
    &&& 1 <= z.rows && 1 <= z.requests && 1 <= x.window && x.window + 1 <= z.listed * z.page
    &&& z.listed <= z.pages
}

/// A listed call takes seven operands, and the pool is the fourth.
proof fn lemma_takes_seven(call: PinnedCall, x: WindowedStoring)
    requires
        is_windowed_storing(call, x),
    ensures
        call.inputs@.len() == 7,
        0 < x.call.z.heads && 0 < x.call.z.dim && 0 < x.call.z.page && 0 < x.kv_heads,
        ({
            let (z, p) = (x.call.z, call.inputs@[3].spec().shape);
            &&& p.len() == 5 && p[0] == z.pages && p[1] == z.page && p[2] == 2
            &&& p[3] == x.kv_heads && p[4] == z.dim
        }),
{
    reveal(is_windowed_storing);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    let (z, p) = (x.call.z, call.inputs@[3].spec().shape);
    assert(shapes.len() == 7);
    assert(shapes[3] == of(p));
    assert(of(p) == seq![z.pages, z.page, 2, x.kv_heads, z.dim]);
    assert(of(p).len() == 5 && of(p)[0] == p[0] && of(p)[1] == p[1] && of(p)[2] == p[2] && of(p)[3]
        == p[3] && of(p)[4] == p[4]);
}

/// Position `j` of request 0 is at place `j % page` of page `j / page`, and no two are at one.
proof fn lemma_places(call: PinnedCall, x: WindowedStoring, j: int)
    requires
        is_windowed_storing(call, x) && has_room(x) && 0 <= j <= x.window,
    ensures
        the_step(call, x).call.place(0, j) == (j / x.call.z.page, j % x.call.z.page),
        0 <= j / x.call.z.page < x.call.z.listed && 0 <= j % x.call.z.page < x.call.z.page,
        j == x.call.z.page * (j / x.call.z.page) + j % x.call.z.page,
{
    let (page, listed) = (x.call.z.page, x.call.z.listed);
    lemma_takes_seven(call, x);
    lemma_fundamental_div_mod(j, page);
    lemma_mod_bound(j, page);
    lemma_div_pos_is_pos(j, page);
    lemma_mul_is_commutative(listed, page);
    lemma_multiply_divide_lt(j, page, listed);
    assert(the_step(call, x).call.before().listed(0, j / page) == j / page);
}

/// Row 0 of request 0 is the step's only row.
proof fn lemma_one_row(call: PinnedCall, x: WindowedStoring, t: int, r: int)
    requires
        the_step(call, x).call.before().is_row_of(t, r),
    ensures
        t == 0 && r == 0,
{
    let c = the_step(call, x).call.before();
    assert(c.start(r) == if r == 0 {
        0int
    } else {
        1int
    } && c.start(r + 1) == 1);
}

/// Its tables are as the contract asks, and row 0 is one of request 0.
proof fn lemma_tables_of_the_step(call: PinnedCall, x: WindowedStoring)
    requires
        is_windowed_storing(call, x) && has_room(x),
    ensures
        ({
            let y = the_step(call, x);
            let c = y.call.before();
            &&& is_windowed_storing(call, y) && y.call.typed(call)
            &&& c.tables_right(1) && c.is_row_of(0, 0) && c.query_known(0)
            &&& c.position(0, 0) == x.window && y.rows_in_window()
        }),
{
    let y = the_step(call, x);
    let c = y.call.before();
    lemma_takes_seven(call, x);
    assert(is_windowed_storing(call, y)) by {
        reveal(is_windowed_storing);
    }
    assert(y.call.typed(call)) by {
        reveal(StoringCall::typed);
    }
    assert(c.start(0) == 0 && c.start(1) == 1 && c.len(0) == x.window + 1);
    assert(c.tables_right(1)) by {
        reveal(PagedCall::tables_right);
        reveal(PagedCall::tables_known);
        reveal(PagedCall::rows_by_request);
        reveal(PagedCall::lengths_right);
        reveal(PagedCall::pages_right);
        assert forall|table: int, i: HloIndex|
            2 <= table < 5 && inside(c.xs[table].ty.shape, i) implies (#[trigger] (c.xs[table].at)(
            c.chip,
            i,
        )) is Int by {
            assert(table == 2 || table == 3 || table == 4);
        }
    }
    assert(c.query_known(0)) by {
        reveal(PagedCall::query_known);
    }
    assert(y.rows_in_window()) by {
        reveal(WindowedStoring::rows_in_window);
        assert forall|r: int| 0 <= r < c.z.requests implies #[trigger] c.start(r + 1) - c.start(r)
            <= y.window by {
            assert(c.start(r + 1) == 1 && 0 <= c.start(r));
        }
    }
}

/// The row's place is no other's: no second row's, and no earlier position's.
proof fn lemma_place_of_its_own(call: PinnedCall, x: WindowedStoring)
    requires
        is_windowed_storing(call, x) && has_room(x),
    ensures
        the_step(call, x).call.no_place_twice() && the_step(call, x).call.no_place_was_there(),
{
    let y = the_step(call, x);
    let c = y.call.before();
    lemma_tables_of_the_step(call, x);
    assert(y.call.no_place_twice()) by {
        reveal(StoringCall::no_place_twice);
        assert forall|t: int, r: int, u: int, s: int|
            #![trigger y.call.place_of_row(t, r), y.call.place_of_row(u, s)]
            c.is_row_of(t, r) && c.is_row_of(u, s) && t != u implies y.call.place_of_row(t, r)
            != y.call.place_of_row(u, s) by {
            lemma_one_row(call, x, t, r);
            lemma_one_row(call, x, u, s);
        }
    }
    assert(y.call.no_place_was_there()) by {
        reveal(StoringCall::no_place_was_there);
        assert forall|t: int, r: int, s: int, j: int|
            #![trigger y.call.place_of_row(t, r), y.call.place(s, j)]
            c.is_row_of(t, r) && 0 <= s < y.call.z.requests && c.start(s) < c.start(s + 1) && 0 <= j
                < y.call.had(s) implies y.call.place_of_row(t, r) != y.call.place(s, j) by {
            lemma_one_row(call, x, t, r);
            assert(s == 0 && y.call.had(0) == x.window) by {
                assert(c.start(s) == if s == 0 {
                    0int
                } else {
                    1int
                } && c.start(s + 1) == 1);
            }
            lemma_places(call, x, j);
            lemma_places(call, x, x.window);
        }
    }
}

/// What the request's positions hold in the pool that comes back: a 1 at the first, a 2 at the
/// row's own, which is what the kernel stored there, and a 0 between them.
proof fn lemma_numbers_behind(
    call: PinnedCall,
    x: WindowedStoring,
    w: RunStart,
    (half, j): (int, int),
    (g, e): (int, int),
)
    requires
        is_windowed_storing(call, x) && has_room(x) && 0 < w.chips && kernel_stores_windowed(
            w,
            call,
        ),
        0 <= half < 2 && 0 <= j <= x.window && 0 <= g < x.kv_heads && 0 <= e < x.call.z.dim,
    ensures
        the_step(call, x).behind(w, call.kernel()).kept(w, (0, half), j, (g, e)) == HloNum::Real(
            if j == 0 {
                1real
            } else if j == x.window {
                2real
            } else {
                0real
            },
        ),
{
    let (y, k, page) = (the_step(call, x), call.kernel(), x.call.z.page);
    let c = y.call.before();
    lemma_takes_seven(call, x);
    lemma_tables_of_the_step(call, x);
    lemma_place_of_its_own(call, x);
    lemma_places(call, x, j);
    lemma_places(call, x, x.window);
    let i = seq![j / page, j % page, half, g, e];
    assert(may_store_windowed(y, w, call, 1));
    assert(y.rows_in_window() && c.tables_right(1));
    assert(y.behind(w, k).call.listed(0, j / page) == j / page);
    let p = call.inputs@[3].spec().shape;
    assert(inside(p, i)) by {
        reveal(inside);
        assert(i.len() == 5 && i[0] < p[0] && i[1] < p[1] && i[2] < p[2] && i[3] < p[3] && i[4]
            < p[4]);
        assert forall|d: int| 0 <= d < i.len() implies 0 <= #[trigger] i[d] < p[d] by {
            assert(d == 0 || d == 1 || d == 2 || d == 3 || d == 4);
        }
    }
    assert(y.call.xs[3].ty.shape == p);
    if j == x.window {
        assert(y.call.is_at(0, 0, i));
        assert(y.new_number(i[2], 0, (i[3], i[4])) == HloNum::Real(2real));
        reveal(windowed_stores_numbers);
        assert(y.call.left(w, k, i) == HloNum::Held(Element::Bf16, 2real));
    } else {
        assert forall|t: int, r: int| !#[trigger] y.call.is_at(t, r, i) by {
            if y.call.is_at(t, r, i) {
                lemma_one_row(call, x, t, r);
            }
        }
        reveal(windowed_keeps_the_rest);
        assert(y.call.left(w, k, i) == (y.call.xs[3].at)(y.call.chip, i));
        if j / page == 0 && j % page == 0 {
            lemma_mul_basics(page);
        }
        if j == 0 {
            vstd::arithmetic::div_mod::lemma_basic_div(0, page);
            vstd::arithmetic::div_mod::lemma_small_mod(0nat, page as nat);
        }
    }
    reveal(rebitten);
}

/// Number `n` of the row's key heads one behind the other is one of a head.
proof fn lemma_of_a_head(n: int, heads: int, dim: int)
    requires
        0 <= n < heads * dim && 0 < dim,
    ensures
        0 <= n / dim < heads && 0 <= n % dim < dim,
{
    lemma_mul_is_commutative(heads, dim);
    lemma_multiply_divide_lt(n, dim, heads);
    lemma_div_pos_is_pos(n, dim);
    lemma_mod_bound(n, dim);
}

/// **Of each listed text whose call has room for it the statements speak, and of a row that its
/// window keeps a position from.** `x` gives the call's sizes. The position left out holds a 1.
/// What the row sees are zeros and, last, its own twos, which the kernel stored; and what the
/// kernel gives the row is the operator's value of these.
proof fn the_statements_speak_of_a_window(call: PinnedCall, x: WindowedStoring, w: RunStart) -> (y:
    WindowedStoring)
    requires
        is_windowed_storing(call, x) && has_room(x),
        w.exact && 0 < w.chips,
        kernel_stores_windowed(w, call) && kernel_attends_windowed_behind(w, call),
    ensures
        is_windowed_storing(call, y) && y.call.before().is_row_of(0, 0),
        ({
            let b = y.behind(w, call.kernel());
            &&& b.sees_from(0, 0) == 1 && b.kept(w, (0, 1), 0, (0, 0)) == HloNum::Real(1real)
            &&& forall|half: int, j: int, n: int|
                0 <= half < 2 && 0 <= j < x.window && 0 <= n < x.kv_heads * x.call.z.dim
                    ==> #[trigger] b.sees(w, (0, 0), half)[j][n] == if j + 1 == x.window {
                    2real
                } else {
                    0real
                }
            &&& b.attended(w, 0, 0) is Some
            &&& forall|h: int, e: int|
                0 <= h < x.call.z.heads && 0 <= e < x.call.z.dim ==> #[trigger] y.call.given(
                    w,
                    call.kernel(),
                    0,
                    h,
                    e,
                ) == HloNum::Real(b.attended(w, 0, 0)->0[h * x.call.z.dim + e])
        }),
{
    let (y, k) = (the_step(call, x), call.kernel());
    let (b, c) = (y.behind(w, k), y.call.before());
    lemma_takes_seven(call, x);
    lemma_tables_of_the_step(call, x);
    lemma_place_of_its_own(call, x);
    assert(b.call.position(0, 0) == c.position(0, 0) && b.call.len(0) == x.window + 1);
    lemma_a_row_has_a_value(b, w);
    lemma_numbers_behind(call, x, w, (1, 0), (0, 0));
    assert(b.request_whole(w, 0)) by {
        reveal(WindowedCall::request_whole);
        assert forall|half: int, j: int, g: int, e: int|
            0 <= half < 2 && 0 <= j < b.call.len(0) && 0 <= g < b.kv_heads && 0 <= e
                < b.call.z.dim implies (#[trigger] b.kept(w, (0, half), j, (g, e))) is Real by {
            lemma_numbers_behind(call, x, w, (half, j), (g, e));
        }
    }
    assert forall|half: int, j: int, n: int|
        0 <= half < 2 && 0 <= j < x.window && 0 <= n < x.kv_heads
            * x.call.z.dim implies #[trigger] b.sees(w, (0, 0), half)[j][n] == if j + 1
        == x.window {
        2real
    } else {
        0real
    } by {
        let dim = x.call.z.dim;
        lemma_of_a_head(n, x.kv_heads, dim);
        lemma_numbers_behind(call, x, w, (half, 1 + j), (n / dim, n % dim));
    }
    assert forall|h: int, e: int|
        0 <= h < x.call.z.heads && 0 <= e < x.call.z.dim implies #[trigger] y.call.given(
        w,
        k,
        0,
        h,
        e,
    ) == HloNum::Real(b.attended(w, 0, 0)->0[h * x.call.z.dim + e]) by {
        reveal(kernel_attends_windowed_behind);
        assert(may_store_windowed(y, w, call, 1));
        assert(c.tables_right(1) && y.rows_in_window());
    }
    y
}

} // verus!
