//! **What is believed of a windowed attention says something of each listed text**
//! (`the_statement_speaks_of_a_window`). A statement about listed kernels holds of every other one
//! for nothing, and of a listed one too, if no step could meet its premises. Here is a step that
//! meets them all, for any call of a listed text whose types have room for it: one request of one
//! position more than the window, and one row, its last. The row sees all but the first position;
//! that one holds a 1 where all others hold a 0. The kernel's result is the operator's value of
//! what the row sees, and the operator has a value there.
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloElements, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{attention::*, attention_windowed::*};
#[cfg(verus_keep_ghost)]
use coral_math::real::lemma_root_exists;
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention::{
    all_see, attention_exact, attention_fits, heads_of, marks_of, members, reach_of, seen, sees,
    KeySight,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention_scaled::{attention_scaled_exact, rescaled_inputs};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::lemma_fundamental_div_mod, mul::lemma_mul_basics};
use vstd::prelude::*;

verus! {

/// The nine words, one below the other.
proof fn the_nine_words(x: WindowedCall)
    ensures
        ({
            let z = x.call.z;
            let mask: nat = if x.window == 0 {
                1
            } else {
                2
            };
            x.words() == seq![
                1,
                z.heads as nat,
                x.kv_heads as nat,
                z.dim as nat,
                mask,
                x.window as nat,
                0,
                0,
                x.divisor as nat,
            ]
        }),
{
}

/// The operands: queries of zeros; a pool that has a 1 at the first place of its first page and a 0
/// at each other; entry `p` of each request's list is page `p`; request 0 has `long` positions and
/// row 0, and no other request has any.
spec fn operands(call: PinnedCall, long: int) -> Seq<HloValue> {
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
                        1
                    },
                ),
        ),
    ]
}

/// The call of these operands, by the sizes, the window and the divisor of `x`.
spec fn the_step(call: PinnedCall, x: WindowedCall) -> WindowedCall {
    WindowedCall { call: PagedCall { z: x.call.z, xs: operands(call, x.window + 1), chip: 0 }, ..x }
}

/// The types have room for it.
spec fn has_room(x: WindowedCall) -> bool {
    let z = x.call.z;
    &&& 1 <= z.rows && 1 <= z.requests && 1 <= x.window && x.window + 1 <= z.listed * z.page
    &&& z.listed <= z.pages
}

/// A listed call takes five operands.
proof fn lemma_takes_five(call: PinnedCall, x: WindowedCall)
    requires
        is_windowed(call, x),
    ensures
        call.inputs@.len() == 5,
        0 < x.call.z.heads && 0 < x.call.z.dim && 0 < x.call.z.page && 0 < x.kv_heads,
{
    reveal(is_windowed);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    assert(shapes.len() == 5);
}

/// Its tables are as the contract asks, and row 0 is one of request 0.
proof fn lemma_tables_of_the_step(call: PinnedCall, x: WindowedCall)
    requires
        is_windowed(call, x) && has_room(x),
    ensures
        ({
            let y = the_step(call, x);
            &&& is_windowed(call, y) && y.typed(call)
            &&& y.call.tables_right(1) && y.call.is_row_of(0, 0) && y.call.query_known(0)
            &&& y.call.position(0, 0) == x.window && y.sees_from(0, 0) == 1
        }),
{
    let y = the_step(call, x);
    let c = y.call;
    lemma_takes_five(call, x);
    assert(is_windowed(call, y)) by {
        reveal(is_windowed);
    }
    assert(y.typed(call)) by {
        reveal(WindowedCall::typed);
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
}

/// Each listed position of the request holds a number: a 1 at the first, and a 0 at each other.
proof fn lemma_numbers_of_the_step(
    call: PinnedCall,
    x: WindowedCall,
    w: RunStart,
    half: int,
    j: int,
    at: (int, int),
)
    requires
        is_windowed(call, x) && has_room(x) && 0 <= j,
    ensures
        the_step(call, x).kept(w, (0, half), j, at) == HloNum::Real(
            if j == 0 {
                1real
            } else {
                0real
            },
        ),
{
    let y = the_step(call, x);
    let page = y.call.z.page;
    lemma_takes_five(call, x);
    lemma_fundamental_div_mod(j, page);
    if j / page == 0 && j % page == 0 {
        lemma_mul_basics(page);
        assert(j == 0);
    }
    if j == 0 {
        vstd::arithmetic::div_mod::lemma_basic_div(0, page);
        vstd::arithmetic::div_mod::lemma_small_mod(0nat, page as nat);
    }
    assert(y.call.listed(0, j / page) == j / page);
    reveal(rebitten);
}

/// With one place an item and no marks the last member's query sees its own place.
pub(super) proof fn lemma_sees_its_own(r: KeySight, marks: Seq<Tensor>, m: nat)
    requires
        r.places == 1 && 1 <= m && r.skip == 0,
        r.mask == 2 ==> 1 <= r.window,
    ensures
        seen(r, marks, m, 0).len() > 0,
{
    broadcast use vstd::seq_lib::group_filter_ensures;

    reveal(seen);
    lemma_mul_basics(m as int);
    lemma_mul_basics(m - 1);
    let s = Seq::new(m * r.places, |t: int| t as nat);
    let f = |t: nat| sees(r, marks, m, 0, t);
    let own = (m - 1) as nat;
    assert(s[own as int] == own && f(own));
    assert(s.filter(f).contains(own));
}

/// The operator has a value for a row at position `window`, whatever numbers it sees.
pub(super) proof fn lemma_a_row_has_a_value(y: WindowedCall, w: RunStart)
    requires
        0 < y.call.z.heads && 0 < y.call.z.dim && 0 < y.kv_heads,
        1 <= y.window && y.call.position(0, 0) == y.window,
    ensures
        y.sees_from(0, 0) == 1 && y.attended(w, 0, 0) is Some,
{
    let z = y.call.z;
    let ins = seq![seq![y.call.query(0)], y.sees(w, (0, 0), 0), y.sees(w, (0, 0), 1)];
    let (words, own) = (y.words(), rescaled_inputs(y.words(), ins));
    let first = words.subrange(0, 8);
    let m = own[1].len();
    assert(m == y.window && own[2].len() == m);
    vstd::arithmetic::mul::lemma_mul_nonnegative(z.heads, z.dim);
    vstd::arithmetic::mul::lemma_mul_nonnegative(y.kv_heads, z.dim);
    lemma_mul_basics(z.heads * z.dim);
    lemma_mul_basics(y.kv_heads * z.dim);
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

/// **Of each listed text whose call has room for it the statement speaks, and of a row that its
/// window keeps a position from.** `x` gives the call's sizes. The position left out holds a 1, all
/// that the row sees are zeros, and what the kernel gives the row is the operator's value.
proof fn the_statement_speaks_of_a_window(call: PinnedCall, x: WindowedCall, w: RunStart) -> (y:
    WindowedCall)
    requires
        is_windowed(call, x) && has_room(x),
        w.exact && 0 < w.chips && kernel_attends_windowed(w, call),
    ensures
        is_windowed(call, y) && y.call.is_row_of(0, 0) && y.sees_from(0, 0) == 1,
        y.kept(w, (0, 1), 0, (0, 0)) == HloNum::Real(1real),
        forall|half: int, j: int, n: int|
            0 <= half < 2 && 0 <= j < x.window && 0 <= n < x.kv_heads * x.call.z.dim
                ==> #[trigger] y.sees(w, (0, 0), half)[j][n] == 0real,
        y.attended(w, 0, 0) is Some,
        forall|h: int, e: int|
            0 <= h < x.call.z.heads && 0 <= e < x.call.z.dim ==> #[trigger] y.call.given(
                w,
                call.kernel(),
                0,
                h,
                e,
            ) == HloNum::Real(y.attended(w, 0, 0)->0[h * x.call.z.dim + e]),
{
    let y = the_step(call, x);
    lemma_takes_five(call, x);
    lemma_tables_of_the_step(call, x);
    lemma_a_row_has_a_value(y, w);
    lemma_numbers_of_the_step(call, x, w, 1, 0, (0, 0));
    assert(y.request_whole(w, 0)) by {
        reveal(WindowedCall::request_whole);
        assert forall|half: int, j: int, g: int, e: int|
            0 <= half < 2 && 0 <= j < y.call.len(0) && 0 <= g < y.kv_heads && 0 <= e
                < y.call.z.dim implies (#[trigger] y.kept(w, (0, half), j, (g, e))) is Real by {
            lemma_numbers_of_the_step(call, x, w, half, j, (g, e));
        }
    }
    assert forall|half: int, j: int, n: int|
        0 <= half < 2 && 0 <= j < x.window && 0 <= n < x.kv_heads
            * x.call.z.dim implies #[trigger] y.sees(w, (0, 0), half)[j][n] == 0real by {
        let dim = x.call.z.dim;
        lemma_numbers_of_the_step(call, x, w, half, 1 + j, (n / dim, n % dim));
    }
    assert forall|h: int, e: int|
        0 <= h < x.call.z.heads && 0 <= e < x.call.z.dim implies #[trigger] y.call.given(
        w,
        call.kernel(),
        0,
        h,
        e,
    ) == HloNum::Real(y.attended(w, 0, 0)->0[h * x.call.z.dim + e]) by {
        reveal(kernel_attends_windowed);
        assert(y.window == x.window && y.divisor == x.divisor && y.kv_heads == x.kv_heads);
        assert(y.call.tables_right(1));
    }
    y
}

} // verus!
