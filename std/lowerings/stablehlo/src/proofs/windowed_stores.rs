//! **The pool behind a windowed attention that stores the step's rows itself**
//! ([`crate::proofs::attention_windowed_stores`]): element by element it is what our own store
//! leaves of the same step (`lemma_windowed_element`), and a live row's key and value read back as
//! the numbers that the kernel was given (`lemma_windowed_row_back`). It is what
//! [`crate::proofs::attention_stores`] and [`crate::proofs::storing_reads`] show of the kernel with
//! one key head.
//!
//! The kernel takes and gives the pool in the module's own order, all heads' keys and then their
//! values, so no two orders have to be told apart here. Its three premises about places are the
//! launch's: no two rows have one slot, no slot is a place from before the step, and no request has
//! more rows in the step than a row sees (`lemma_rows_in_window`). The last is a comparison of two
//! numbers that the check of the port makes and promises (`check_window` of the checked half); it
//! is never assumed.
//!
//! What the kernel does is believed (`kernel_stores_windowed`) and stands in the words of each
//! lemma that rests on it.
#[cfg(verus_keep_ghost)]
use crate::calls::{PinnedCall, PinnedKernel};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
use crate::meaning::RunStart; // the type of a run's call, also in a plain build
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning};
use crate::proofs::attention_windowed_stores::WindowedStoring;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::{lemma_place_of_row, lemma_request_at, request_at},
    attention::*,
    attention_stores::*,
    attention_windowed_stores::*,
    rows::cell,
    store::*,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse,
        lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_nonnegative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- No more rows than the window
/// No request begins behind the live rows: they stand one behind the other and end there.
proof fn lemma_start_among_the_live(c: PagedCall, live: int, r: int)
    requires
        c.rows_by_request(live),
        0 <= r <= c.z.requests,
    ensures
        c.start(r) <= live,
    decreases c.z.requests - r,
{
    reveal(PagedCall::rows_by_request);
    if r < c.z.requests {
        lemma_start_among_the_live(c, live, r + 1);
        assert(c.start(r) <= c.start(r + 1));
    }
}

/// **No request has more rows in the step than a row sees**, where the step's tables are as the
/// contract asks and the kernel has no more rows than its window has positions.
pub(crate) proof fn lemma_rows_in_window(x: WindowedStoring, live: int)
    requires
        x.call.before().tables_right(live),
        x.window > 0 ==> x.call.z.rows <= x.window,
    ensures
        x.rows_in_window(),
{
    let c = x.call.before();
    assert(c.rows_by_request(live)) by {
        reveal(PagedCall::tables_right);
    }
    reveal(WindowedStoring::rows_in_window);
    if x.window > 0 {
        assert forall|r: int| 0 <= r < c.z.requests implies #[trigger] c.start(r + 1) - c.start(r)
            <= x.window by {
            lemma_start_among_the_live(c, live, r + 1);
            reveal(PagedCall::rows_by_request);
            assert(0 <= c.start(r));
        }
    }
}

// ---------------------------------------------------------------- One step
/// The element of the pool that is number `e` of the key (`half` 0) or the value (1) of row `t` of
/// request `r`: number `e % dim` of key head `e / dim`, at the row's place.
// verus-lint: allow(no-new-open-spec): an index by name
pub open spec fn stored_place(
    x: WindowedStoring,
    (t, r): (int, int),
    half: int,
    e: int,
) -> HloIndex {
    let (page, at) = x.call.place_of_row(t, r);
    seq![page, at, half, e / x.call.z.dim, e % x.call.z.dim]
}

/// **The call is the step's**, against a store of our own that is given the rows as the kernel left
/// them: the tables and the places are one (`same_places`), the pool before the step is the
/// kernel's operand, and what our store is given of a row is what stands at the row's place behind
/// the call.
#[verifier::opaque]
pub open spec fn windowed_one_step(
    x: WindowedStoring,
    y: ReadAfterStore,
    w: RunStart,
    k: PinnedKernel,
) -> bool {
    let (c, z) = (x.call, x.call.z);
    &&& same_places(c, y, w, k) && y.t.element is U16
    &&& y.t.shape[2] == 2 && y.t.shape[3] == x.kv_heads && y.t.shape[4] == z.dim
    &&& forall|i: PoolElement|
        inside(y.t.shape, i.index()) ==> #[trigger] ((y.from.pool)(w).at)(c.chip, i.index()) == (
        c.xs[3].at)(c.chip, i.index())
    &&& forall|t: int, r: int, half: int, e: int|
        #![trigger c.before().is_row_of(t, r), left_for(y, w, half, t, e)]
        c.before().is_row_of(t, r) && 0 <= half < 2 && 0 <= e < x.kv_heads * z.dim ==> left_for(
            y,
            w,
            half,
            t,
            e,
        ) == c.left(w, k, stored_place(x, (t, r), half, e))
}

/// What the lemmas below rest on: the call is a listed kernel's that keeps to its statement, on a
/// chip of the run, of one step with `y`, whose facts the launch says; and the step has no more
/// rows than the window.
#[verifier::opaque]
pub open spec fn windowed_step(
    x: WindowedStoring,
    y: ReadAfterStore,
    w: RunStart,
    call: PinnedCall,
) -> bool {
    &&& is_windowed_storing(call, x) && x.call.typed(call) && 0 <= x.call.chip < w.chips
    &&& windowed_one_step(x, y, w, call.kernel()) && launch_says(y, w)
    &&& x.window > 0 ==> x.call.z.rows <= x.window
}

/// The pool of the kernel has the module's type.
proof fn lemma_one_pool(x: WindowedStoring, y: ReadAfterStore, w: RunStart, call: PinnedCall)
    requires
        windowed_step(x, y, w, call),
    ensures
        x.call.xs[3].ty.shape == y.t.shape,
        0 < x.call.z.page && 0 < x.call.z.dim && 0 < x.kv_heads,
{
    reveal(windowed_step);
    reveal(windowed_one_step);
    reveal(same_places);
    reveal(is_windowed_storing);
    reveal(StoringCall::typed);
    let (z, s) = (x.call.z, x.call.xs[3].ty.shape);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    assert(shapes.len() == 7);
    assert(shapes[3] == seq![z.pages, z.page, 2, x.kv_heads, z.dim]);
    assert(shapes[3] == of(s));
    assert(of(s).len() == 5);
    assert(of(s)[0] == z.pages && of(s)[1] == z.page && of(s)[2] == 2 && of(s)[3] == x.kv_heads
        && of(s)[4] == z.dim);
    assert(s =~= y.t.shape);
}

/// **What the kernel is asked with is there**: of the places what the launch says of the slots, and
/// of the window what the check compared.
pub(crate) proof fn lemma_may_store_windowed(
    x: WindowedStoring,
    y: ReadAfterStore,
    w: RunStart,
    call: PinnedCall,
)
    requires
        windowed_step(x, y, w, call),
    ensures
        may_store_windowed(x, w, call, y.live) && x.call.no_place_was_there(),
{
    lemma_one_pool(x, y, w, call);
    reveal(windowed_step);
    assert(same_places(x.call, y, w, call.kernel())) by {
        reveal(windowed_one_step);
    }
    lemma_places_by_slots(x.call, y, w, call.kernel());
    lemma_rows_in_window(x, y.live);
}

// ---------------------------------------------------------------- One pool
/// A number of a head stands in its row behind those of the heads before it, and is found so.
proof fn lemma_in_its_row(heads: int, dim: int, (g, e): (int, int))
    requires
        0 <= g < heads && 0 <= e < dim,
    ensures
        0 <= g * dim + e < heads * dim,
        (g * dim + e) / dim == g && (g * dim + e) % dim == e,
{
    lemma_mul_nonnegative(g, dim);
    lemma_mul_inequality(g + 1, heads, dim);
    lemma_mul_is_distributive_add_other_way(dim, g, 1);
    lemma_fundamental_div_mod_converse(g * dim + e, dim, g, e);
}

/// And a number of a row is one of a head.
proof fn lemma_of_a_head(heads: int, dim: int, e: int)
    requires
        0 < dim && 0 <= e < heads * dim,
    ensures
        0 <= e / dim < heads && 0 <= e % dim < dim,
{
    lemma_fundamental_div_mod(e, dim);
    lemma_mod_bound(e, dim);
    lemma_div_pos_is_pos(e, dim);
    lemma_mul_is_commutative(heads, dim);
    lemma_multiply_divide_lt(e, dim, heads);
}

/// The element is at the place of row `t`: our own store has it from the row, and the row as it was
/// left has it from there.
proof fn lemma_at_a_row(
    x: WindowedStoring,
    y: ReadAfterStore,
    w: RunStart,
    call: PinnedCall,
    left: HloMeaning,
    (i, t, r): (PoolElement, int, int),
)
    requires
        windowed_step(x, y, w, call) && inside(y.t.shape, i.index()),
        stored_at(y.t, y.rows, y.from, left, w, x.call.chip, i),
        x.call.is_at(t, r, i.index()),
    ensures
        (left(w).at)(x.call.chip, i.index()) == x.call.left(w, call.kernel(), i.index()),
{
    let (c, k, z, slots) = (x.call, call.kernel(), x.call.z, (y.from.slots)(w));
    lemma_one_pool(x, y, w, call);
    assert(launch_says(y, w) && windowed_one_step(x, y, w, k)) by {
        reveal(windowed_step);
    }
    assert(same_places(c, y, w, k) && y.t.shape[1] == z.page && y.t.shape[2] == 2 && y.t.shape[3]
        == x.kv_heads && y.t.shape[4] == z.dim && y.call.chip == c.chip) by {
        reveal(windowed_one_step);
        reveal(same_places);
    }
    assert(0 <= i.half < 2 && 0 <= i.head < x.kv_heads && 0 <= i.number < z.dim) by {
        reveal(inside);
        let at = i.index();
        assert(at[2] < y.t.shape[2] && at[3] < y.t.shape[3] && at[4] < y.t.shape[4]);
    }
    lemma_slot_is_place(c, y, w, k, (t, r));
    assert(index_at(slots, c.chip, t) == HloNum::Int(i.slot(y.t)) && 0 <= t < y.rows) by {
        reveal(launch_says);
        reveal(slots_asked);
        reveal(slots_known);
        reveal(ReadAfterStore::one_step);
        assert(y.slot(w, t) == slot_of(slots, c.chip, t));
    }
    let e = i.in_row(y.t);
    lemma_in_its_row(x.kv_heads, z.dim, (i.head, i.number));
    assert(stored_place(x, (t, r), i.half, e) =~= i.index());
    assert(left_for(y, w, i.half, t, e) == c.left(w, k, i.index())) by {
        reveal(windowed_one_step);
        assert(c.before().is_row_of(t, r));
    }
    reveal(stored_at);
}

/// The element is at no row's place: both leave what was there.
proof fn lemma_at_no_row(
    x: WindowedStoring,
    y: ReadAfterStore,
    w: RunStart,
    call: PinnedCall,
    left: HloMeaning,
    i: PoolElement,
)
    requires
        windowed_step(x, y, w, call) && kernel_stores_windowed(w, call),
        inside(y.t.shape, i.index()),
        stored_at(y.t, y.rows, y.from, left, w, x.call.chip, i),
        forall|t: int, r: int| !#[trigger] x.call.is_at(t, r, i.index()),
    ensures
        (left(w).at)(x.call.chip, i.index()) == x.call.left(w, call.kernel(), i.index()),
{
    let (c, k, slots) = (x.call, call.kernel(), (y.from.slots)(w));
    lemma_one_pool(x, y, w, call);
    lemma_may_store_windowed(x, y, w, call);
    assert(launch_says(y, w) && windowed_one_step(x, y, w, k)) by {
        reveal(windowed_step);
    }
    assert(same_places(c, y, w, k) && y.t.shape[1] == c.z.page) by {
        reveal(windowed_one_step);
        reveal(same_places);
    }
    assert(0 <= i.page && 0 <= i.position < c.z.page) by {
        reveal(inside);
        let at = i.index();
        assert(0 <= at[0] && 0 <= at[1] < y.t.shape[1]);
    }
    assert forall|t: int| 0 <= t < y.rows implies #[trigger] index_at(slots, c.chip, t)
        != HloNum::Int(i.slot(y.t)) by {
        if index_at(slots, c.chip, t) == HloNum::Int(i.slot(y.t)) {
            lemma_slot_has_a_row(c, y, w, k, (i, t));
            let (u, r) = choose|u: int, r: int| #[trigger]
                c.before().is_row_of(u, r) && c.place_of_row(u, r) == (i.page, i.position);
            assert(c.is_at(u, r, i.index()));
        }
    }
    assert(c.left(w, k, i.index()) == (c.xs[3].at)(c.chip, i.index())) by {
        reveal(windowed_keeps_the_rest);
        assert(c.before().tables_right(y.live) && x.rows_in_window());
    }
    reveal(stored_at);
    reveal(windowed_one_step);
}

/// **One element: the kernel leaves there what our own store does.** It holds in both readings.
pub(crate) proof fn lemma_windowed_element(
    x: WindowedStoring,
    y: ReadAfterStore,
    w: RunStart,
    call: PinnedCall,
    left: HloMeaning,
    i: PoolElement,
)
    requires
        windowed_step(x, y, w, call) && kernel_stores_windowed(w, call),
        stores(y.t, y.rows, y.from, left) && inside(y.t.shape, i.index()),
    ensures
        (left(w).at)(x.call.chip, i.index()) == x.call.left(w, call.kernel(), i.index()),
{
    assert(stored_at(y.t, y.rows, y.from, left, w, x.call.chip, i)) by {
        reveal(windowed_step);
        reveal(windowed_one_step);
        reveal(same_places);
        reveal(launch_says);
        reveal(stores);
    }
    if exists|t: int, r: int| #[trigger] x.call.is_at(t, r, i.index()) {
        let (t, r) = choose|t: int, r: int| #[trigger] x.call.is_at(t, r, i.index());
        lemma_at_a_row(x, y, w, call, left, (i, t, r));
    } else {
        lemma_at_no_row(x, y, w, call, left, i);
    }
}

// ---------------------------------------------------------------- The numbers
/// **Number `e` of a live row's key or value reads back as the kernel was given it**, if it is
/// known.
pub(crate) proof fn lemma_windowed_row_back(
    x: WindowedStoring,
    y: ReadAfterStore,
    w: RunStart,
    call: PinnedCall,
    (t, r): (int, int),
    (half, e): (int, int),
)
    requires
        windowed_step(x, y, w, call) && kernel_stores_windowed(w, call),
        x.call.before().is_row_of(t, r) && 0 <= half < 2 && 0 <= e < x.kv_heads * x.call.z.dim,
        x.new_number(half, t, (e / x.call.z.dim, e % x.call.z.dim)) is Real,
    ensures
        rebitten(w.decode, left_for(y, w, half, t, e), Element::U16, Element::Bf16) == x.new_number(
            half,
            t,
            (e / x.call.z.dim, e % x.call.z.dim),
        ),
{
    let (c, k, z) = (x.call, call.kernel(), x.call.z);
    let i = stored_place(x, (t, r), half, e);
    lemma_one_pool(x, y, w, call);
    lemma_may_store_windowed(x, y, w, call);
    lemma_of_a_head(x.kv_heads, z.dim, e);
    lemma_row_is_placed(c, y.live, (t, r));
    assert(windowed_one_step(x, y, w, k)) by {
        reveal(windowed_step);
    }
    assert(inside(c.xs[3].ty.shape, i)) by {
        reveal(windowed_one_step);
        reveal(same_places);
        reveal(inside);
        assert forall|d: int| 0 <= d < i.len() implies 0 <= #[trigger] i[d] < y.t.shape[d] by {
            assert(d == 0 || d == 1 || d == 2 || d == 3 || d == 4);
        }
    }
    assert(c.is_at(t, r, i));
    let n = x.new_number(half, t, (e / z.dim, e % z.dim));
    assert(c.left(w, k, i) == HloNum::Held(Element::Bf16, n->Real_0)) by {
        reveal(windowed_stores_numbers);
        assert(c.before().tables_right(y.live) && x.rows_in_window());
    }
    assert(left_for(y, w, half, t, e) == c.left(w, k, i)) by {
        reveal(windowed_one_step);
    }
    reveal(rebitten);
}

// ---------------------------------------------------------------- The rows as the kernel left them
/// The call of a chip in each run.
pub type StoringRuns = spec_fn(RunStart) -> WindowedStoring;

/// **The rows as the kernel left them in the pool**, the keys (`half` 0) or the values, all key
/// heads of a row one behind the other: at row `t` what stands at its place behind the call, as a
/// row of the request that begins last before it (`request_at`). They are what a store of our own
/// would be given.
pub(crate) open spec fn windowed_rows_left(
    at: StoringRuns,
    k: PinnedKernel,
    ty: Ty,
    half: int,
) -> HloMeaning {
    |w: RunStart|
        HloValue {
            ty,
            at: |c: int, i: HloIndex|
                {
                    let x = at(w);
                    let r = request_at(x.call.behind(w, k), i[0], x.call.z.requests);
                    x.call.left(w, k, stored_place(x, (i[0], r), half, i[1]))
                },
        }
}

/// **Against a store of these rows the call is the step's.**
pub(crate) proof fn lemma_windowed_one_step(
    at: StoringRuns,
    y: ReadAfterStore,
    w: RunStart,
    (k, ty): (PinnedKernel, Ty),
)
    requires
        same_places(at(w).call, y, w, k) && y.call.tables_right(y.live) && y.t.element is U16,
        y.t.shape[2] == 2 && y.t.shape[3] == at(w).kv_heads && y.t.shape[4] == at(w).call.z.dim,
        (y.from.pool)(w) == at(w).call.xs[3],
        y.from.keys == windowed_rows_left(at, k, ty, 0),
        y.from.values == windowed_rows_left(at, k, ty, 1),
    ensures
        windowed_one_step(at(w), y, w, k),
{
    let (x, c) = (at(w), at(w).call);
    assert(y.call == c.behind(w, k)) by {
        reveal(same_places);
    }
    assert(y.call.rows_by_request(y.live)) by {
        reveal(PagedCall::tables_right);
    }
    assert forall|t: int, r: int, half: int, e: int|
        #![trigger c.before().is_row_of(t, r), left_for(y, w, half, t, e)]
        c.before().is_row_of(t, r) && 0 <= half < 2 && 0 <= e < x.kv_heads
            * c.z.dim implies left_for(y, w, half, t, e) == c.left(
        w,
        k,
        stored_place(x, (t, r), half, e),
    ) by {
        assert(seq![t, e][0] == t && seq![t, e][1] == e);
        assert(y.call.xs[4] == c.before().xs[4]);
        assert(y.call.is_row_of(t, r));
        lemma_request_at(y.call, y.live, t, r, c.z.requests);
    }
    reveal(windowed_one_step);
}

} // verus!
