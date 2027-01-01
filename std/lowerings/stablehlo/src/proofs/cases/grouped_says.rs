//! **What is believed of an attention over a picture says something of each listed text**
//! (`the_statement_speaks_of_a_picture`), as [`super::windowed_says`] has it of the others. The
//! step that meets all premises: one request, whose rows are one whole picture, behind as many
//! positions as the window has, or none where there is no window. The picture's first row sees all
//! that comes behind it in the step; with a window it does not see the request's first position,
//! which alone holds a 1.
//!
//! And three steps that do not meet them: a picture whose second row ends elsewhere, one that has
//! begun before the step, and a row that is said to see behind its request.
#[cfg(verus_keep_ghost)]
use super::windowed_says::lemma_sees_its_own;
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::grouped::GROUP, PinnedCall};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloElements, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{attention::*, attention_grouped::*, attention_windowed::*};
#[cfg(verus_keep_ghost)]
use coral_math::real::lemma_root_exists;
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention::{
    all_see, attention_exact, attention_fits, heads_of, marks_of, members, reach_of, seen,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention_scaled::rescaled_inputs;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_basic_div, lemma_fundamental_div_mod, lemma_small_mod},
    mul::{lemma_mul_basics, lemma_mul_nonnegative},
};
use vstd::prelude::*;

verus! {

/// The operands: queries of zeros; a pool that has a 1 at the first place of its first page and a 0
/// at each other; entry `p` of each request's list is page `p`; request 0 has `long` positions and
/// the first `GROUP` rows, and no other request has any; and row `t` ends at `high(t)`.
spec fn operands(call: PinnedCall, long: int, high: spec_fn(int) -> int) -> Seq<HloValue> {
    let of = |i: int, at: HloElements| HloValue { ty: call.inputs@[i].spec(), at };
    seq![
        of(0, |c: int, i: HloIndex| HloNum::Real(0real)),
        of(
            1,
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
        of(2, |c: int, i: HloIndex| HloNum::Int(i[1])),
        of(
            3,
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
            4,
            |c: int, i: HloIndex|
                HloNum::Int(
                    if i[0] == 0 {
                        0
                    } else {
                        GROUP as int
                    },
                ),
        ),
        of(5, |c: int, i: HloIndex| HloNum::Int(high(i[0]))),
    ]
}

/// The call of these operands, by the sizes, the window and the divisor of `x`.
spec fn a_step(
    call: PinnedCall,
    x: GroupedCall,
    long: int,
    high: spec_fn(int) -> int,
) -> GroupedCall {
    let of = PagedCall { z: x.of.call.z, xs: operands(call, long, high), chip: 0 };
    GroupedCall { of: WindowedCall { call: of, ..x.of } }
}

/// The step of the example: the picture stands behind as many positions as the window has, and all
/// its rows end with it. The words count from 7 positions before the first listed one.
spec fn the_step(call: PinnedCall, x: GroupedCall) -> GroupedCall {
    let long = x.of.window + GROUP;
    a_step(call, x, long, |t: int| long + 7)
}

/// The types have room for it.
spec fn has_room(x: GroupedCall) -> bool {
    let z = x.of.call.z;
    &&& GROUP <= z.rows && 1 <= z.requests && 0 <= x.of.window
    &&& x.of.window + GROUP <= z.listed * z.page && z.listed <= z.pages
}

/// A listed call takes six operands.
proof fn lemma_takes_six(call: PinnedCall, x: GroupedCall)
    requires
        is_grouped(call, x),
    ensures
        call.inputs@.len() == 6,
        0 < x.of.call.z.heads && 0 < x.of.call.z.dim && 0 < x.of.call.z.page && 0 < x.of.kv_heads,
{
    reveal(is_grouped);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    assert(shapes.len() == 6);
}

/// The tables of such a step are as the contract asks.
proof fn lemma_tables_of_a_step(
    call: PinnedCall,
    x: GroupedCall,
    long: int,
    high: spec_fn(int) -> int,
)
    requires
        is_grouped(call, x) && has_room(x) && GROUP <= long <= x.of.call.z.listed
            * x.of.call.z.page,
    ensures
        ({
            let y = a_step(call, x, long, high);
            let c = y.of.call;
            &&& is_grouped(call, y) && y.of.typed(call) && c.tables_right(GROUP as int)
            &&& c.start(0) == 0 && c.start(1) == GROUP && c.len(0) == long
            &&& forall|t: int, r: int| #[trigger] c.is_row_of(t, r) <==> r == 0 && 0 <= t < GROUP
            &&& forall|t: int| #[trigger] c.query_known(t)
            &&& forall|t: int| #[trigger] y.high(t) == high(t)
        }),
{
    let y = a_step(call, x, long, high);
    let c = y.of.call;
    lemma_takes_six(call, x);
    assert(is_grouped(call, y)) by {
        reveal(is_grouped);
    }
    assert(y.of.typed(call)) by {
        reveal(WindowedCall::typed);
    }
    assert(c.start(0) == 0 && c.start(1) == GROUP && c.len(0) == long);
    assert(c.tables_right(GROUP as int)) by {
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
    assert forall|t: int| #[trigger] c.query_known(t) by {
        reveal(PagedCall::query_known);
    }
}

/// **The step of the example is one that the kernel may rest on**, and its first row sees the whole
/// picture.
proof fn lemma_the_step_is_right(call: PinnedCall, x: GroupedCall)
    requires
        is_grouped(call, x) && has_room(x),
    ensures
        ({
            let y = the_step(call, x);
            &&& y.groups_right() && y.of.call.position(0, 0) == x.of.window
            &&& y.sees_to(0, 0) == x.of.window + GROUP
            &&& y.of.sees_from(0, 0) == if x.of.window == 0 {
                0int
            } else {
                1
            }
        }),
{
    let (y, long) = (the_step(call, x), x.of.window + GROUP);
    let c = y.of.call;
    lemma_tables_of_a_step(call, x, long, |t: int| long + 7);
    lemma_takes_six(call, x);
    assert(y.groups_right()) by {
        reveal(GroupedCall::groups_right);
        assert forall|t: int, r: int| #[trigger] c.is_row_of(t, r) implies y.group_right(t, r) by {
            assert(y.high(t) == long + 7 && y.high(t + 1) == long + 7);
            assert(y.high(t - 1) == long + 7 && y.high(c.start(1) - 1) == long + 7);
            assert(y.sees_to(t, 0) == long && y.sees_to(t - 1, 0) == long);
            assert(c.position(t, 0) == x.of.window + t);
        }
    }
    assert(y.high(0) == long + 7 && y.high(c.start(1) - 1) == long + 7);
}

/// Each listed position of the request holds a number: a 1 at the first, and a 0 at each other.
proof fn lemma_numbers_of_the_step(
    call: PinnedCall,
    x: GroupedCall,
    w: RunStart,
    half: int,
    j: int,
    at: (int, int),
)
    requires
        is_grouped(call, x) && 0 <= j,
    ensures
        the_step(call, x).of.kept(w, (0, half), j, at) == HloNum::Real(
            if j == 0 {
                1real
            } else {
                0real
            },
        ),
{
    let y = the_step(call, x);
    let page = y.of.call.z.page;
    lemma_takes_six(call, x);
    lemma_fundamental_div_mod(j, page);
    if j / page == 0 && j % page == 0 {
        lemma_mul_basics(page);
        assert(j == 0);
    }
    if j == 0 {
        lemma_basic_div(0, page);
        lemma_small_mod(0nat, page as nat);
    }
    assert(y.of.call.listed(0, j / page) == j / page);
    reveal(rebitten);
}

/// The operator has a value for a row that sees a position at all, whatever numbers it sees.
proof fn lemma_a_row_of_a_group_has_a_value(y: GroupedCall, w: RunStart, (t, r): (int, int))
    requires
        0 < y.of.call.z.heads && 0 < y.of.call.z.dim && 0 < y.of.kv_heads,
        y.of.sees_from(t, r) < y.sees_to(t, r),
    ensures
        y.attended(w, t, r) is Some,
{
    let (z, g) = (y.of.call.z, y.of.kv_heads);
    let ins = seq![seq![y.of.call.query(t)], y.sees(w, (t, r), 0), y.sees(w, (t, r), 1)];
    let (words, own) = (y.words(), rescaled_inputs(y.words(), ins));
    let first = words.subrange(0, 8);
    let m = own[1].len();
    assert(m == y.sees_to(t, r) - y.of.sees_from(t, r) && own[2].len() == m);
    lemma_mul_nonnegative(z.heads, z.dim);
    lemma_mul_nonnegative(g, z.dim);
    lemma_mul_basics(z.heads * z.dim);
    lemma_mul_basics(g * z.dim);
    assert(attention_fits(first, own)) by {
        reveal(attention_fits);
        reveal(members);
    }
    lemma_root_exists(z.dim as real);
    assert(all_see(reach_of(first), marks_of(first, own), m)) by {
        reveal(all_see);
        assert forall|p: nat| p < 1 implies #[trigger] seen(
            reach_of(first),
            marks_of(first, own),
            m,
            p,
        ).len() > 0 by {
            assert(p == 0);
            lemma_sees_its_own(reach_of(first), marks_of(first, own), m);
        }
    }
    assert(heads_of(first).dim == z.dim);
    reveal(attention_exact);
}

/// **Of each listed text whose call has room for it the statement speaks, and of a row that sees
/// the rows behind it.** `x` gives the call's sizes. The picture's first row sees its `GROUP`
/// positions, all but its own behind it in the step, and those of its window; and what the kernel
/// gives the row is the operator's value of that. With a window the 1 at the first position is left
/// out.
proof fn the_statement_speaks_of_a_picture(call: PinnedCall, x: GroupedCall, w: RunStart) -> (y:
    GroupedCall)
    requires
        is_grouped(call, x) && has_room(x),
        w.exact && 0 < w.chips && kernel_attends_grouped(w, call),
    ensures
        is_grouped(call, y) && y.of.call.is_row_of(0, 0),
        y.sees_to(0, 0) == y.of.call.position(0, 0) + GROUP,
        y.sees(w, (0, 0), 0).len() >= GROUP,
        y.of.kept(w, (0, 1), 0, (0, 0)) == HloNum::Real(1real),
        x.of.window > 0 ==> forall|half: int, j: int, n: int|
            0 <= half < 2 && 0 <= j < y.sees(w, (0, 0), half).len() && 0 <= n < x.of.kv_heads
                * x.of.call.z.dim ==> #[trigger] y.sees(w, (0, 0), half)[j][n] == 0real,
        y.attended(w, 0, 0) is Some,
        forall|h: int, e: int|
            0 <= h < x.of.call.z.heads && 0 <= e < x.of.call.z.dim ==> #[trigger] y.of.call.given(
                w,
                call.kernel(),
                0,
                h,
                e,
            ) == HloNum::Real(y.attended(w, 0, 0)->0[h * x.of.call.z.dim + e]),
{
    let (y, long) = (the_step(call, x), x.of.window + GROUP);
    lemma_takes_six(call, x);
    lemma_tables_of_a_step(call, x, long, |t: int| long + 7);
    lemma_the_step_is_right(call, x);
    lemma_a_row_of_a_group_has_a_value(y, w, (0, 0));
    lemma_numbers_of_the_step(call, x, w, 1, 0, (0, 0));
    assert(y.of.call.is_row_of(0, 0) && y.of.call.query_known(0));
    assert(y.of.request_whole(w, 0)) by {
        reveal(WindowedCall::request_whole);
        assert forall|half: int, j: int, g: int, e: int|
            0 <= half < 2 && 0 <= j < y.of.call.len(0) && 0 <= g < y.of.kv_heads && 0 <= e
                < y.of.call.z.dim implies (#[trigger] y.of.kept(
            w,
            (0, half),
            j,
            (g, e),
        )) is Real by {
            lemma_numbers_of_the_step(call, x, w, half, j, (g, e));
        }
    }
    if x.of.window > 0 {
        assert forall|half: int, j: int, n: int|
            0 <= half < 2 && 0 <= j < y.sees(w, (0, 0), half).len() && 0 <= n < x.of.kv_heads
                * x.of.call.z.dim implies #[trigger] y.sees(w, (0, 0), half)[j][n] == 0real by {
            let dim = x.of.call.z.dim;
            lemma_numbers_of_the_step(call, x, w, half, 1 + j, (n / dim, n % dim));
        }
    }
    assert forall|h: int, e: int|
        0 <= h < x.of.call.z.heads && 0 <= e < x.of.call.z.dim implies #[trigger] y.of.call.given(
        w,
        call.kernel(),
        0,
        h,
        e,
    ) == HloNum::Real(y.attended(w, 0, 0)->0[h * x.of.call.z.dim + e]) by {
        reveal(kernel_attends_grouped);
        assert(y.of.call.tables_right(GROUP as int) && y.groups_right());
    }
    y
}

// ---------------------------------------------------------------- Steps that are none
/// **Lies about a picture are refused by what is asked of `high`**, each at the row that it is told
/// of: of such a step nothing is believed.
proof fn a_picture_that_is_not_whole_is_refused(call: PinnedCall, x: GroupedCall)
    requires
        is_grouped(call, x) && has_room(x),
    ensures
        ({
            let long = x.of.window + GROUP;
            // The second row ends a position before the others.
            &&& !a_step(
                call,
                x,
                long,
                |t: int|
                    if t == 1 {
                        long - 1
                    } else {
                        long
                    },
            ).group_right(
                0,
                0,
            )
            // The picture's first half stood before the step: the rows of the second half see to
            // its end, and text is behind them.
            &&& !a_step(
                call,
                x,
                long,
                |t: int|
                    if t < GROUP / 2 {
                        x.of.window + GROUP / 2
                    } else {
                        x.of.window + t + 1
                    },
            ).group_right(
                0,
                0,
            )
            // The last row but one is said to see a position more than the request has.
            &&& !a_step(
                call,
                x,
                long,
                |t: int|
                    if t == GROUP - 2 {
                        long + 1
                    } else {
                        long
                    },
            ).group_right(GROUP - 2, 0)
        }),
{
    let long = x.of.window + GROUP;
    let cut = |t: int|
        if t == 1 {
            long - 1
        } else {
            long
        };
    let begun = |t: int|
        if t < GROUP / 2 {
            x.of.window + GROUP / 2
        } else {
            x.of.window + t + 1
        };
    let behind = |t: int|
        if t == GROUP - 2 {
            long + 1
        } else {
            long
        };
    lemma_tables_of_a_step(call, x, long, cut);
    lemma_tables_of_a_step(call, x, long, begun);
    lemma_tables_of_a_step(call, x, long, behind);
    let (a, b, c) = (
        a_step(call, x, long, cut),
        a_step(call, x, long, begun),
        a_step(call, x, long, behind),
    );
    assert(a.high(0) == long && a.high(1) == long - 1 && a.high(GROUP - 1) == long);
    assert(b.high(0) == x.of.window + GROUP / 2 && b.high(GROUP - 1) == long);
    assert(c.high(GROUP - 2) == long + 1 && c.high(GROUP - 1) == long);
}

/// A step without a picture is as before: a row whose sight ends with itself sees what a row of
/// text sees by the window, or all up to its own.
proof fn a_row_of_text_sees_up_to_its_own(
    y: GroupedCall,
    w: RunStart,
    (t, r): (int, int),
    half: int,
)
    requires
        y.sees_to(t, r) == y.of.call.position(t, r) + 1,
    ensures
        y.sees(w, (t, r), half) == y.of.sees(w, (t, r), half),
{
    assert(y.sees(w, (t, r), half) =~= y.of.sees(w, (t, r), half));
}

} // verus!
