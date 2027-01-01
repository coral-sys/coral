//! **What the pinned attentions compute that see through a window**, as far as it is known: the
//! part of [`super::known_kernels`] for the texts that the list has with a window and a divisor
//! ([`crate::calls::believed::sighted`]). It keeps to the three statements that are believed of
//! them, for each call at once.
//!
//! - **It knows such a call by its pool**, whose third dimension is the key and the value and whose
//!   fourth the key heads; with one key head the two stand the other way round
//!   ([`super::attention`]). The window and the divisor are the list's, for no type shows them.
//! - **One that stores** leaves the pool as it was, to the bit, but for each row at its place,
//!   where it says the row's number if that is known. Then it attends over what it left.
//! - **Where what it gives hangs on something that is not known it says nothing**: a table, a
//!   query, a key or a value of the request at any listed position, those before the window too. A
//!   function that named a number there would be false of the chips.
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::sighted::sight_of, CallRole, PinnedCall, PinnedKernel};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::*, attention::*, attention_stores::*, attention_windowed::*,
    attention_windowed_stores::*, fitting::*, known_kernels::*,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What they compute
/// The pool, operand `pool`, has its key heads behind the key and the value.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn has_key_heads(xs: Seq<HloValue>, pool: int) -> bool {
    xs[pool].ty.shape.len() == 5 && xs[pool].ty.shape[2] == 2
}

/// The call that only reads, by its operands and by what the list has for its text.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn window_given(k: PinnedKernel, xs: Seq<HloValue>, chip: int) -> WindowedCall {
    let s = sight_of(k)->0;
    WindowedCall {
        call: PagedCall { z: sizes_given(xs, 1, 2), xs, chip },
        kv_heads: xs[1].ty.shape[3] as int,
        window: s.window as int,
        divisor: s.divisor as int,
    }
}

/// The call that also stores.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn storing_window_given(
    k: PinnedKernel,
    xs: Seq<HloValue>,
    chip: int,
) -> WindowedStoring {
    let s = sight_of(k)->0;
    WindowedStoring {
        call: StoringCall { z: sizes_given(xs, 3, 4), xs, chip },
        kv_heads: xs[3].ty.shape[3] as int,
        window: s.window as int,
        divisor: s.divisor as int,
    }
}

/// **Element `i` of what such an attention gives**: the operator's number for the row, where its
/// query and its whole request are numbers.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn known_windowed_row(
    x: WindowedCall,
    decode: spec_fn(Element, int) -> HloNum,
    i: HloIndex,
) -> HloNum {
    let r = request_of(x.call, i[0], x.call.z.requests);
    let w = some_run(decode);
    if has_tables(x.call) && x.call.is_row_of(i[0], r) && x.call.query_known(i[0])
        && x.request_whole(w, r) {
        HloNum::Real(x.attended(w, i[0], r)->0[i[1] * x.call.z.dim + i[2]])
    } else {
        HloNum::Unknown
    }
}

/// **Element `i` of the pool that a kernel leaves which stores**: the pool's own bits, or at a
/// row's place that row's number, if it is known.
#[verifier::opaque]
pub open spec fn known_windowed_pool(x: WindowedStoring, i: HloIndex) -> HloNum {
    let c = x.call;
    let t = row_at(c, i, c.z.rows);
    if !has_tables(c.before()) || !(c.xs[3].ty.element is U16) {
        HloNum::Unknown
    } else if t >= 0 {
        match x.new_number(i[2], t, (i[3], i[4])) {
            HloNum::Real(n) => if i[2] == 0 || i[2] == 1 {
                HloNum::Held(Element::Bf16, n)
            } else {
                HloNum::Unknown
            },
            _ => HloNum::Unknown,
        }
    } else {
        (c.xs[3].at)(c.chip, i)
    }
}

/// The pool that it leaves on every chip.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn windowed_pool_left(k: PinnedKernel, xs: Seq<HloValue>) -> HloValue {
    HloValue {
        ty: xs[3].ty,
        at: |chip: int, i: HloIndex| known_windowed_pool(storing_window_given(k, xs, chip), i),
    }
}

/// What it attends over behind its own store.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn window_behind(k: PinnedKernel, xs: Seq<HloValue>, chip: int) -> WindowedCall {
    let x = storing_window_given(k, xs, chip);
    WindowedCall {
        call: x.call.over(windowed_pool_left(k, xs)),
        kv_heads: x.kv_heads,
        window: x.window,
        divisor: x.divisor,
    }
}

/// **What a pinned attention gives whose pool has key heads**: element `i` of its result `n` on
/// chip `chip`. Of a text that is not on the list it says nothing.
#[verifier::opaque]
pub open spec fn known_by_window(
    decode: spec_fn(Element, int) -> HloNum,
    k: PinnedKernel,
    xs: Seq<HloValue>,
    n: int,
    (chip, i): (int, HloIndex),
) -> HloNum {
    if sight_of(k) is None {
        HloNum::Unknown
    } else if k.role is AttendPaged && n == 1 {
        known_windowed_pool(storing_window_given(k, xs, chip), i)
    } else if k.role is AttendPaged && n == 0 {
        known_windowed_row(window_behind(k, xs, chip), decode, i)
    } else if k.role is AttendPagedRead && n == 0 {
        known_windowed_row(window_given(k, xs, chip), decode, i)
    } else {
        HloNum::Unknown
    }
}

/// The run's kernel `k` computes that, wherever it is given such a pool.
#[verifier::opaque]
pub open spec fn computes_by_window(w: RunStart, k: PinnedKernel) -> bool {
    forall|xs: Seq<HloValue>, n: int, chip: int, i: HloIndex|
        (k.role is AttendPagedRead && xs.len() == 5 && has_key_heads(xs, 1)) || (
        k.role is AttendPaged && xs.len() == 7 && has_key_heads(xs, 3)) ==> #[trigger] (w.kernels)(
            k,
            xs,
            n,
        )(chip, i) == known_by_window(w.decode, k, xs, n, (chip, i))
}

// ---------------------------------------------------------------- The call is found
/// What the function takes the operands of a reading call for is the call.
proof fn lemma_the_window(call: PinnedCall, x: WindowedCall)
    requires
        is_windowed(call, x) && x.typed(call),
    ensures
        x == window_given(call.kernel(), x.call.xs, x.call.chip),
        sight_of(call.kernel()) is Some && call.role is AttendPagedRead && x.call.xs.len() == 5,
        has_key_heads(x.call.xs, 1) && 0 < x.call.z.heads && 0 < x.call.z.dim,
{
    lemma_as_listed(call, x);
    reveal(is_windowed);
    reveal(WindowedCall::typed);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    assert(shapes.len() == 5);
    let xs = x.call.xs;
    assert(xs[0].ty == call.inputs@[0].spec() && xs[1].ty == call.inputs@[1].spec() && xs[2].ty
        == call.inputs@[2].spec());
    let p = xs[1].ty.shape;
    let (z, g) = (x.call.z, x.kv_heads);
    assert(shapes[1] == of(p));
    assert(of(p) == seq![z.pages, z.page, 2, g, z.dim]);
    assert(of(p).len() == 5 && of(p)[2] == 2);
    assert(p.len() == 5 && of(p)[2] == p[2] as int);
    assert(sizes_given(xs, 1, 2) == sizes_of(call));
}

/// And of one that stores.
proof fn lemma_the_storing_window(call: PinnedCall, x: WindowedStoring)
    requires
        is_windowed_storing(call, x) && x.call.typed(call),
    ensures
        x == storing_window_given(call.kernel(), x.call.xs, x.call.chip),
        sight_of(call.kernel()) is Some && call.role is AttendPaged && x.call.xs.len() == 7,
        has_key_heads(x.call.xs, 3) && 0 < x.call.z.heads && 0 < x.call.z.dim,
        x.call.xs[3].ty.element is U16,
{
    lemma_storing_as_listed(call, x);
    reveal(is_windowed_storing);
    reveal(StoringCall::typed);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    assert(shapes.len() == 7);
    let xs = x.call.xs;
    assert(xs[0].ty == call.inputs@[0].spec() && xs[3].ty == call.inputs@[3].spec() && xs[4].ty
        == call.inputs@[4].spec());
    let p = xs[3].ty.shape;
    assert(shapes[3] == of(p));
    assert(of(p).len() == 5 && of(p)[2] == 2 && of(p)[2] == p[2] as int);
    assert(sizes_given(xs, 3, 4) == storing_sizes(call));
}

// ---------------------------------------------------------------- The rows
/// The row's own request is the one that the function takes.
proof fn lemma_known_windowed_row(
    x: WindowedCall,
    w: RunStart,
    live: int,
    (t, r): (int, int),
    (h, e): (int, int),
)
    requires
        x.call.tables_right(live) && x.call.is_row_of(t, r) && x.call.query_known(t),
        x.request_whole(w, r) && 0 < x.call.z.heads && 0 < x.call.z.dim,
    ensures
        known_windowed_row(x, w.decode, seq![t, h, e]) == HloNum::Real(
            x.attended(w, t, r)->0[h * x.call.z.dim + e],
        ),
{
    let (i, v, c) = (seq![t, h, e], some_run(w.decode), x.call);
    assert(i[0] == t && i[1] == h && i[2] == e);
    let q = request_of(c, t, c.z.requests);
    lemma_request_of(c, t, r, c.z.requests);
    assert(has_tables(c)) by {
        reveal(has_tables);
    }
    assert(c.rows_by_request(live)) by {
        reveal(PagedCall::tables_right);
    }
    lemma_one_request(c, live, t, r, q);
    assert(x.request_whole(v, r)) by {
        reveal(WindowedCall::request_whole);
        assert forall|half: int, j: int, g: int, n: int| #[trigger]
            x.kept(v, (r, half), j, (g, n)) == x.kept(w, (r, half), j, (g, n)) by {}
    }
    lemma_windowed_by_reading(x, w, v, (t, r));
}

/// **One that only reads keeps to its statement.**
pub(crate) proof fn lemma_it_reads_by_window(w: RunStart, call: PinnedCall)
    requires
        computes_by_window(w, call.kernel()),
    ensures
        kernel_attends_windowed(w, call),
{
    reveal(kernel_attends_windowed);
    let k = call.kernel();
    assert forall|x: WindowedCall, live: int, t: int, r: int, h: int, e: int|
        #![trigger x.call.tables_right(live), x.call.is_row_of(t, r), x.call.given(w, k, t, h, e), x.window, x.divisor, x.kv_heads]
        w.exact && is_windowed(call, x) && x.typed(call) && 0 <= x.call.chip < w.chips
            && x.call.tables_right(live) && x.call.is_row_of(t, r) && x.call.query_known(t)
            && x.request_whole(w, r) && 0 <= h < x.call.z.heads && 0 <= e
            < x.call.z.dim implies x.call.given(w, k, t, h, e) == HloNum::Real(
        x.attended(w, t, r)->0[h * x.call.z.dim + e],
    ) by {
        lemma_the_window(call, x);
        let (xs, chip, i) = (x.call.xs, x.call.chip, seq![t, h, e]);
        assert((w.kernels)(k, xs, 0)(chip, i) == known_by_window(w.decode, k, xs, 0, (chip, i)))
            by {
            reveal(computes_by_window);
        }
        reveal(known_by_window);
        lemma_known_windowed_row(x, w, live, (t, r), (h, e));
    }
}

// ---------------------------------------------------------------- The store
/// What is left of a call that the words let in.
proof fn lemma_what_is_left(w: RunStart, call: PinnedCall, x: WindowedStoring, live: int)
    requires
        computes_by_window(w, call.kernel()) && may_store_windowed(x, w, call, live),
    ensures
        forall|i: HloIndex| #[trigger]
            x.call.left(w, call.kernel(), i) == known_windowed_pool(x, i),
        has_tables(x.call.before()) && x.call.before().rows_by_request(live),
        x.call.xs[3].ty.element is U16 && x.call.xs[3].ty.shape.len() == 5
            && x.call.xs[3].ty.shape[2] == 2,
{
    lemma_the_storing_window(call, x);
    let (k, xs, chip) = (call.kernel(), x.call.xs, x.call.chip);
    assert forall|i: HloIndex| #[trigger] x.call.left(w, k, i) == known_windowed_pool(x, i) by {
        assert((w.kernels)(k, xs, 1)(chip, i) == known_by_window(w.decode, k, xs, 1, (chip, i)))
            by {
            reveal(computes_by_window);
        }
        reveal(known_by_window);
    }
    reveal(has_tables);
    reveal(PagedCall::tables_right);
    assert(x.call.before().tables_right(live));
}

/// **One that stores leaves what it is to leave.**
pub(crate) proof fn lemma_it_stores_by_window(w: RunStart, call: PinnedCall)
    requires
        computes_by_window(w, call.kernel()),
    ensures
        kernel_stores_windowed(w, call),
{
    let k = call.kernel();
    assert(windowed_keeps_the_rest(w, call)) by {
        reveal(windowed_keeps_the_rest);
        assert forall|x: WindowedStoring, live: int, i: HloIndex|
            #![trigger x.call.before().tables_right(live), x.call.left(w, k, i), x.rows_in_window()]
            may_store_windowed(x, w, call, live) && inside(x.call.xs[3].ty.shape, i) && (forall|
                t: int,
                r: int,
            |
                !#[trigger] x.call.is_at(t, r, i)) implies x.call.left(w, k, i) == (
        x.call.xs[3].at)(x.call.chip, i) by {
            lemma_what_is_left(w, call, x, live);
            lemma_row_at(x.call, i, x.call.z.rows);
            reveal(known_windowed_pool);
        }
    }
    assert(windowed_stores_numbers(w, call)) by {
        reveal(windowed_stores_numbers);
        assert forall|x: WindowedStoring, live: int, i: HloIndex, t: int, r: int|
            #![trigger x.call.before().tables_right(live), x.call.left(w, k, i), x.call.is_at(t, r, i), x.rows_in_window()]
            may_store_windowed(x, w, call, live) && inside(x.call.xs[3].ty.shape, i)
                && x.call.is_at(t, r, i) implies (x.new_number(
            i[2],
            t,
            (i[3], i[4]),
        ) matches HloNum::Real(n) ==> x.call.left(w, k, i) == HloNum::Held(Element::Bf16, n)) by {
            let c = x.call;
            let u = row_at(c, i, c.z.rows);
            let s = request_of(c.before(), u, c.z.requests);
            lemma_what_is_left(w, call, x, live);
            lemma_a_row_of_the_call(c.before(), live, t, r);
            lemma_a_row_is_found(c, live, i, (t, r), c.z.rows);
            lemma_row_at(c, i, c.z.rows);
            assert(t == u) by {
                reveal(StoringCall::no_place_twice);
                assert(c.place_of_row(t, r) == c.place_of_row(u, s));
            }
            assert(0 <= i[2] < 2) by {
                reveal(inside);
            }
            reveal(known_windowed_pool);
        }
    }
}

/// What the call has behind its store is what the function takes for it.
proof fn lemma_behind_the_store(w: RunStart, call: PinnedCall, x: WindowedStoring)
    requires
        computes_by_window(w, call.kernel()),
        is_windowed_storing(call, x) && x.call.typed(call),
    ensures
        x.behind(w, call.kernel()) == window_behind(call.kernel(), x.call.xs, x.call.chip),
        x.behind(w, call.kernel()).call == x.call.over(
            windowed_pool_left(call.kernel(), x.call.xs),
        ),
{
    lemma_the_storing_window(call, x);
    let (k, xs) = (call.kernel(), x.call.xs);
    let pool = windowed_pool_left(k, xs);
    assert((w.kernels)(k, xs, 1) =~= pool.at) by {
        assert forall|c: int, j: HloIndex| #[trigger]
            (w.kernels)(k, xs, 1)(c, j) == (pool.at)(c, j) by {
            reveal(computes_by_window);
            reveal(known_by_window);
        }
    }
}

/// Another pool leaves the tables, the rows and the queries as they are.
proof fn lemma_as_before(x: StoringCall, pool: HloValue, live: int, t: int, r: int)
    requires
        x.before().tables_right(live) && x.before().is_row_of(t, r) && x.before().query_known(t),
    ensures
        x.over(pool).tables_right(live) && x.over(pool).is_row_of(t, r) && x.over(pool).query_known(
            t,
        ),
{
    let c = x.over(pool);
    lemma_same_tables(x, x.xs[3], pool, live);
    assert(c.query_known(t)) by {
        reveal(PagedCall::query_known);
        assert forall|n: int| 0 <= n < c.z.heads * c.z.dim implies (#[trigger] c.asked(
            t,
            n,
        )) is Real by {
            assert(x.before().asked(t, n) is Real);
        }
    }
}

/// What it gives is the row that the function works out over that pool.
proof fn lemma_what_a_row_gets(w: RunStart, call: PinnedCall, x: WindowedStoring, i: HloIndex)
    requires
        computes_by_window(w, call.kernel()),
        is_windowed_storing(call, x) && x.call.typed(call),
    ensures
        (w.kernels)(call.kernel(), x.call.xs, 0)(x.call.chip, i) == known_windowed_row(
            window_behind(call.kernel(), x.call.xs, x.call.chip),
            w.decode,
            i,
        ),
{
    lemma_the_storing_window(call, x);
    let (k, xs, chip) = (call.kernel(), x.call.xs, x.call.chip);
    assert((w.kernels)(k, xs, 0)(chip, i) == known_by_window(w.decode, k, xs, 0, (chip, i))) by {
        reveal(computes_by_window);
    }
    reveal(known_by_window);
}

/// **And attends over that.**
pub(crate) proof fn lemma_it_attends_by_window(w: RunStart, call: PinnedCall)
    requires
        computes_by_window(w, call.kernel()),
    ensures
        kernel_attends_windowed_behind(w, call),
{
    reveal(kernel_attends_windowed_behind);
    let k = call.kernel();
    assert forall|x: WindowedStoring, live: int, t: int, r: int, h: int, e: int|
        #![trigger x.call.before().tables_right(live), x.call.before().is_row_of(t, r), x.call.given(w, k, t, h, e), x.rows_in_window()]
        w.exact && may_store_windowed(x, w, call, live) && x.call.no_place_was_there()
            && x.call.before().is_row_of(t, r) && x.call.before().query_known(t) && x.behind(
            w,
            k,
        ).request_whole(w, r) && 0 <= h < x.call.z.heads && 0 <= e
            < x.call.z.dim implies x.call.given(w, k, t, h, e) == HloNum::Real(
        x.behind(w, k).attended(w, t, r)->0[h * x.call.z.dim + e],
    ) by {
        lemma_the_storing_window(call, x);
        let b = window_behind(k, x.call.xs, x.call.chip);
        lemma_behind_the_store(w, call, x);
        lemma_as_before(x.call, windowed_pool_left(k, x.call.xs), live, t, r);
        lemma_what_a_row_gets(w, call, x, seq![t, h, e]);
        lemma_known_windowed_row(b, w, live, (t, r), (h, e));
    }
}

/// **All three at once**, of whatever call. Of a call of another form they say nothing.
pub(crate) proof fn lemma_it_keeps_by_window(w: RunStart, call: PinnedCall)
    requires
        computes_by_window(w, call.kernel()),
    ensures
        kernel_attends_windowed(w, call) && kernel_stores_windowed(w, call)
            && kernel_attends_windowed_behind(w, call),
{
    lemma_it_reads_by_window(w, call);
    lemma_it_stores_by_window(w, call);
    lemma_it_attends_by_window(w, call);
}

// ---------------------------------------------------------------- Given bits it leaves bits
/// The query is no numbers, so of the row nothing is said.
proof fn lemma_no_windowed_row_of_bits(
    x: WindowedCall,
    decode: spec_fn(Element, int) -> HloNum,
    i: HloIndex,
)
    requires
        fits(x.call.xs[0]),
    ensures
        known_windowed_row(x, decode, i) is Unknown,
{
    if has_tables(x.call) && x.call.query_known(i[0]) {
        lemma_no_query_of_bits(x.call, i[0]);
    }
}

/// An element of the pool is its own bits, or nothing is said of it.
proof fn lemma_a_windowed_pool_of_bits(x: WindowedStoring, i: HloIndex)
    requires
        x.call.xs.len() == 7 && forall|j: int|
            0 <= j < x.call.xs.len() ==> fits(#[trigger] x.call.xs[j]),
    ensures
        fits_type(Element::U16, known_windowed_pool(x, i)),
{
    let c = x.call;
    assert(fits(c.xs[1]) && fits(c.xs[2]) && fits(c.xs[3]));
    reveal(fits);
    assert(fits_type(c.xs[3].ty.element, (c.xs[3].at)(c.chip, i)));
    reveal(known_windowed_pool);
    let t = row_at(c, i, c.z.rows);
    if t >= 0 && (i[2] == 0 || i[2] == 1) {
        let new = c.xs[1 + i[2]];
        assert(fits_type(new.ty.element, (new.at)(c.chip, seq![t, i[3], i[4]])));
    }
}

/// **Given nothing but bits it leaves bits.**
pub(crate) proof fn lemma_a_window_leaves_bits(
    decode: spec_fn(Element, int) -> HloNum,
    k: PinnedKernel,
    xs: Seq<HloValue>,
    n: int,
    (chip, i): (int, HloIndex),
)
    requires
        k.role is AttendPagedRead && xs.len() == 5 || k.role is AttendPaged && xs.len() == 7,
        forall|j: int| 0 <= j < xs.len() ==> fits(#[trigger] xs[j]),
    ensures
        fits_type(Element::U16, known_by_window(decode, k, xs, n, (chip, i))),
{
    reveal(known_by_window);
    if sight_of(k) is Some {
        if k.role is AttendPaged && n == 1 {
            lemma_a_windowed_pool_of_bits(storing_window_given(k, xs, chip), i);
        } else if k.role is AttendPaged && n == 0 {
            lemma_no_windowed_row_of_bits(window_behind(k, xs, chip), decode, i);
        } else if n == 0 {
            lemma_no_windowed_row_of_bits(window_given(k, xs, chip), decode, i);
        }
    }
}

} // verus!
