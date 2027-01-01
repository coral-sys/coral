//! **What the pinned kernels compute, as far as it is known** (`known_kernels`): one function for
//! all of them, by the kernel's role and the types of what it is given. It keeps to every statement
//! that is believed of a pinned kernel, for each call at once (`lemma_every_call_keeps`).
//!
//! - **One that stores** leaves the pool as it was, to the bit, but for each row at its place,
//!   where it says the row's number if that is known. Then it attends over what it left.
//! - **One that only reads** attends over the pool that it is given.
//! - **One whose pool has several key heads** does so through the window that the list has for its
//!   text ([`super::known_windows`]).
//! - **Where what it gives hangs on something that is not known it says nothing**: a table, a
//!   query, a key or a value of the request, a new row's number. A function that named a number
//!   there would be false of the chips.
//! - **One that does a recurrent layer's step** gives what [`super::recurrent_kernel`] says, by the
//!   same rule.
//! - **One that adds up V4's experts** gives for each row the sum over the places that name it
//!   ([`super::experts::tiled_known`]), where all that it is made of is known.
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::is_listed_with, CallRole, PinnedCall, PinnedKernel};
#[cfg(verus_keep_ghost)]
use crate::checked::{
    tables::*,
    unit::text::{calls_keep, module_checked},
};
#[cfg(verus_keep_ghost)]
use crate::compose::formats::one_row_each;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Module};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::{element_of, ByteReading},
    num::HloNum,
    ops::*,
    readings::reads_by,
    KernelResults, RunStart,
};
#[cfg(verus_keep_ghost)]
use crate::proofs::table_reads::f32_row_is_its_format;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::*,
    attention::*,
    attention_stores::*,
    attention_windowed::*,
    attention_windowed_stores::*,
    cases::pinned::lemma_the_conditions_can_hold,
    experts::{
        tiled_call::kernel_adds_the_experts,
        tiled_known::{computes_the_sum, known_sum, lemma_a_kernel_adds, lemma_no_sum_of_bits},
    },
    fitting::*,
    known_windows::*,
    recurrent_call::kernel_does_the_step,
    recurrent_kernel::{
        computes_the_step, known_step, lemma_a_kernel_does_the_step, lemma_known_step_fits,
    },
};
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::{ContractWire, RegisteredSpecWire};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What they compute
/// The sizes that the types of the operands give; `pool` and `lists` are the numbers of the
/// operands that are the pool and the requests' lists of pages.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn sizes_given(xs: Seq<HloValue>, pool: int, lists: int) -> PagedSizes {
    PagedSizes {
        rows: xs[0].ty.shape[0] as int,
        heads: xs[0].ty.shape[1] as int,
        dim: xs[0].ty.shape[2] as int,
        pages: xs[pool].ty.shape[0] as int,
        page: xs[pool].ty.shape[1] as int,
        requests: xs[lists].ty.shape[0] as int,
        listed: xs[lists].ty.shape[1] as int,
    }
}

/// The tables are known and as a contract asks them, for some number of live rows.
#[verifier::opaque]
pub open spec fn has_tables(x: PagedCall) -> bool {
    0 < x.z.heads && 0 < x.z.dim && exists|live: int| #[trigger] x.tables_right(live)
}

/// The request below `n` that row `t` is one of; -1 where there is none. No row is one of two
/// requests' (`lemma_one_request`), so it does not matter which is looked at first.
pub closed spec fn request_of(x: PagedCall, t: int, n: int) -> int
    decreases n,
{
    if n <= 0 {
        -1
    } else if x.is_row_of(t, n - 1) {
        n - 1
    } else {
        request_of(x, t, n - 1)
    }
}

/// The row below `n` whose place element `i` of the pool is at; -1 where there is none. A kernel
/// that stores is called with rows of which no two have one place.
pub closed spec fn row_at(x: StoringCall, i: HloIndex, n: int) -> int
    decreases n,
{
    if n <= 0 {
        -1
    } else if x.is_at(n - 1, request_of(x.before(), n - 1, x.z.requests), i) {
        n - 1
    } else {
        row_at(x, i, n - 1)
    }
}

/// **Element `i` of what an attention gives**: the operator's number for the row, where its query
/// and its whole request are numbers.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn known_row(
    x: PagedCall,
    decode: spec_fn(Element, int) -> HloNum,
    i: HloIndex,
) -> HloNum {
    let r = request_of(x, i[0], x.z.requests);
    let w = some_run(decode);
    if has_tables(x) && x.is_row_of(i[0], r) && x.query_known(i[0]) && x.request_whole(w, r) {
        HloNum::Real(x.attended(w, i[0], r)->0[i[1] * x.z.dim + i[2]])
    } else {
        HloNum::Unknown
    }
}

/// **Element `i` of the pool that a kernel leaves which stores**: the pool's own bits, or at a
/// row's place that row's number, if it is known.
#[verifier::opaque]
pub open spec fn known_pool(x: StoringCall, i: HloIndex) -> HloNum {
    let t = row_at(x, i, x.z.rows);
    if !has_tables(x.before()) || !(x.xs[3].ty.element is U16) {
        HloNum::Unknown
    } else if t >= 0 {
        match x.new_number(i[3], t, i[4]) {
            HloNum::Real(n) => if i[3] == 0 || i[3] == 1 {
                HloNum::Held(Element::Bf16, n)
            } else {
                HloNum::Unknown
            },
            _ => HloNum::Unknown,
        }
    } else {
        (x.xs[3].at)(x.chip, i)
    }
}

/// The pool that it leaves on every chip.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub open spec fn pool_left(xs: Seq<HloValue>) -> HloValue {
    HloValue {
        ty: xs[3].ty,
        at: |chip: int, i: HloIndex|
            known_pool(StoringCall { z: sizes_given(xs, 3, 4), xs, chip }, i),
    }
}

/// **What the pinned kernels compute**, by a reading of bits as numbers.
#[verifier::opaque]
pub open spec fn known_kernels(decode: spec_fn(Element, int) -> HloNum) -> KernelResults {
    |k: PinnedKernel, xs: Seq<HloValue>, n: int|
        |chip: int, i: HloIndex|
            if (k.role is AttendPaged && xs.len() == 7 && has_key_heads(xs, 3)) || (
            k.role is AttendPagedRead && xs.len() == 5 && has_key_heads(xs, 1)) {
                known_by_window(decode, k, xs, n, (chip, i))
            } else if k.role is AttendPaged && xs.len() == 7 {
                let x = StoringCall { z: sizes_given(xs, 3, 4), xs, chip };
                if n == 1 {
                    known_pool(x, i)
                } else if n == 0 {
                    known_row(x.over(pool_left(xs)), decode, i)
                } else {
                    HloNum::Unknown
                }
            } else if k.role is AttendPagedRead && xs.len() == 5 && n == 0 {
                known_row(PagedCall { z: sizes_given(xs, 1, 2), xs, chip }, decode, i)
            } else if k.role is RecurrentStep && xs.len() == 12 {
                known_step(decode, xs, n)(chip, i)
            } else if k.role is ExpertsTiled && xs.len() == 10 && n == 0 {
                known_sum(xs)(chip, i)
            } else {
                HloNum::Unknown
            }
}

// ---------------------------------------------------------------- The statements
/// The request that is found is one that the row is of.
pub(crate) proof fn lemma_request_of(x: PagedCall, t: int, r: int, n: int)
    requires
        x.is_row_of(t, r) && r < n,
    ensures
        x.is_row_of(t, request_of(x, t, n)),
    decreases n,
{
    if !x.is_row_of(t, n - 1) {
        lemma_request_of(x, t, r, n - 1);
    }
}

/// The row that is found has its place there.
pub(crate) proof fn lemma_row_at(x: StoringCall, i: HloIndex, n: int)
    ensures
        ({
            let t = row_at(x, i, n);
            t >= 0 ==> x.is_at(t, request_of(x.before(), t, x.z.requests), i)
        }),
    decreases n,
{
    if n > 0 {
        lemma_row_at(x, i, n - 1);
    }
}

/// And one is found if there is one.
pub(crate) proof fn lemma_a_row_is_found(
    x: StoringCall,
    live: int,
    i: HloIndex,
    (t, r): (int, int),
    n: int,
)
    requires
        x.before().rows_by_request(live) && x.is_at(t, r, i) && 0 <= t < n,
    ensures
        row_at(x, i, n) >= 0,
    decreases n,
{
    let q = request_of(x.before(), t, x.z.requests);
    lemma_request_of(x.before(), t, r, x.z.requests);
    lemma_one_request(x.before(), live, t, r, q);
    assert(x.is_at(t, q, i));
    if t < n - 1 {
        lemma_a_row_is_found(x, live, i, (t, r), n - 1);
    }
}

/// A request's row is one of the call's.
pub(crate) proof fn lemma_a_row_of_the_call(x: PagedCall, live: int, t: int, r: int)
    requires
        x.rows_by_request(live) && x.is_row_of(t, r),
    ensures
        0 <= t < x.z.rows,
{
    let last = x.z.requests - 1;
    if r < last {
        lemma_starts_rise(x, live, r + 1, last);
    }
    reveal(PagedCall::rows_by_request);
    assert(0 <= x.start(r) && x.start(last) <= x.start(last + 1));
}

/// The row's own request is the one that the function takes.
proof fn lemma_known_row(
    x: PagedCall,
    w: RunStart,
    live: int,
    (t, r): (int, int),
    (h, e): (int, int),
)
    requires
        x.tables_right(live) && x.is_row_of(t, r) && x.query_known(t) && x.request_whole(w, r),
        0 < x.z.heads && 0 < x.z.dim,
    ensures
        known_row(x, w.decode, seq![t, h, e]) == HloNum::Real(
            x.attended(w, t, r)->0[h * x.z.dim + e],
        ),
{
    let (i, v) = (seq![t, h, e], some_run(w.decode));
    assert(i[0] == t && i[1] == h && i[2] == e);
    let q = request_of(x, t, x.z.requests);
    lemma_request_of(x, t, r, x.z.requests);
    reveal(has_tables);
    assert(x.rows_by_request(live)) by {
        reveal(PagedCall::tables_right);
    }
    lemma_one_request(x, live, t, r, q);
    lemma_whole_by_decode(x, w, v, r);
    lemma_attended_by_reading(x, w, v, t, r);
}

/// Whether a request is numbers hangs on how a run reads bits alone.
proof fn lemma_whole_by_decode(x: PagedCall, w: RunStart, v: RunStart, r: int)
    requires
        w.decode == v.decode && x.request_whole(w, r),
    ensures
        x.request_whole(v, r),
{
    reveal(PagedCall::request_whole);
    assert forall|half: int, j: int, e: int|
        0 <= half < 2 && 0 <= j < x.len(r) && 0 <= e < x.z.dim implies (#[trigger] x.kept(
        v,
        r,
        half,
        j,
        e,
    )) is Real by {
        assert(x.kept(v, r, half, j, e) == x.kept(w, r, half, j, e));
    }
}

/// What such a call is.
proof fn lemma_a_reading_call(call: PinnedCall, z: PagedSizes)
    requires
        is_attention(call, z),
    ensures
        call.role is AttendPagedRead && call.inputs@.len() == 5 && 0 < z.heads && 0 < z.dim,
        call.inputs@[1].spec().shape.len() == 5 && call.inputs@[1].spec().shape[2] == 1,
{
    reveal(is_attention);
    let shapes = Seq::new(call.inputs@.len(), |i: int| call.inputs@[i].spec().shape);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let all = shapes.map_values(of);
    assert(all =~= shapes.map_values(|s: Seq<u64>| s.map_values(|n: u64| n as int)));
    assert(all.len() == 5 && shapes.len() == 5);
    let own = call.inputs@[1].spec().shape;
    assert(all[1] == of(own));
    assert(of(own).len() == 5 && of(own)[2] == 1 && of(own)[2] == own[2] as int);
}

/// What an attention that only reads gives one row.
proof fn lemma_it_gives(
    w: RunStart,
    call: PinnedCall,
    x: PagedCall,
    live: int,
    (t, r): (int, int),
    (h, e): (int, int),
)
    requires
        w.kernels == known_kernels(w.decode) && is_attention(call, x.z),
        x.xs.len() == call.inputs@.len() && forall|i: int|
            0 <= i < x.xs.len() ==> (#[trigger] x.xs[i]).ty == call.inputs@[i].spec(),
        x.tables_right(live) && x.is_row_of(t, r) && x.query_known(t) && x.request_whole(w, r),
    ensures
        x.given(w, call.kernel(), t, h, e) == HloNum::Real(x.attended(w, t, r)->0[h * x.z.dim + e]),
{
    lemma_own_sizes(call, x.z);
    lemma_a_reading_call(call, x.z);
    assert(x.xs[0].ty == call.inputs@[0].spec() && x.xs[1].ty == call.inputs@[1].spec()
        && x.xs[2].ty == call.inputs@[2].spec());
    assert(sizes_given(x.xs, 1, 2) == x.z);
    let own = PagedCall { z: sizes_given(x.xs, 1, 2), xs: x.xs, chip: x.chip };
    assert(own == x);
    reveal(known_kernels);
    lemma_known_row(x, w, live, (t, r), (h, e));
}

/// An attention that only reads keeps to its statement.
proof fn lemma_it_reads(w: RunStart, call: PinnedCall)
    requires
        w.kernels == known_kernels(w.decode),
    ensures
        kernel_attends(w, call),
{
    reveal(kernel_attends);
    assert forall|x: PagedCall, live: int, t: int, r: int, h: int, e: int|
        #![trigger x.tables_right(live), x.is_row_of(t, r), x.given(w, call.kernel(), t, h, e)]
        w.exact && is_listed_with(call.kernel(), x.z.dim) && is_attention(call, x.z) && 0 <= x.chip
            < w.chips && x.xs.len() == call.inputs@.len() && (forall|i: int|
            0 <= i < x.xs.len() ==> (#[trigger] x.xs[i]).ty == call.inputs@[i].spec())
            && x.tables_right(live) && x.is_row_of(t, r) && x.query_known(t) && x.request_whole(
            w,
            r,
        ) && 0 <= h < x.z.heads && 0 <= e < x.z.dim implies x.given(w, call.kernel(), t, h, e)
        == HloNum::Real(x.attended(w, t, r)->0[h * x.z.dim + e]) by {
        lemma_it_gives(w, call, x, live, (t, r), (h, e));
    }
}

/// What the function takes of a storing call is the call.
proof fn lemma_the_call(call: PinnedCall, x: StoringCall)
    requires
        is_storing(call, x.z) && x.typed(call),
    ensures
        x == (StoringCall { z: sizes_given(x.xs, 3, 4), xs: x.xs, chip: x.chip }),
        call.role is AttendPaged && x.xs.len() == 7 && x.xs[3].ty.element is U16,
        0 < x.z.heads && 0 < x.z.dim && x.xs[3].ty.shape.len() == 5 && x.xs[3].ty.shape[3] == 2,
        !has_key_heads(x.xs, 3),
{
    lemma_storing_sizes(call, x.z);
    reveal(is_storing);
    reveal(StoringCall::typed);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    assert(shapes.len() == 7);
    assert(x.xs[0].ty == call.inputs@[0].spec() && x.xs[3].ty == call.inputs@[3].spec()
        && x.xs[4].ty == call.inputs@[4].spec());
    let own = x.xs[3].ty.shape;
    assert(shapes[3] == of(own));
    assert(of(own).len() == 5 && of(own)[3] == 2);
    assert(of(own)[2] == 1 && of(own)[2] == own[2] as int);
}

/// One that stores leaves what it is to leave.
proof fn lemma_it_stores(w: RunStart, call: PinnedCall)
    requires
        w.kernels == known_kernels(w.decode),
    ensures
        kernel_stores(w, call),
{
    reveal(known_kernels);
    reveal(known_pool);
    let k = call.kernel();
    assert forall|x: StoringCall, live: int, i: HloIndex| #[trigger]
        may_store(x, w, call, live, i) implies x.left(w, k, i) == known_pool(x, i) && has_tables(
        x.before(),
    ) && x.xs[3].ty.element is U16 && 0 <= i[3] < 2 && x.before().rows_by_request(live) by {
        lemma_the_call(call, x);
        reveal(has_tables);
        reveal(PagedCall::tables_right);
        assert(x.before().tables_right(live));
        reveal(inside);
    }
    assert(kernel_keeps_the_rest(w, call)) by {
        reveal(kernel_keeps_the_rest);
        assert forall|x: StoringCall, live: int, i: HloIndex|
            #![trigger x.before().tables_right(live), x.left(w, k, i)]
            may_store(x, w, call, live, i) && (forall|t: int, r: int|
                !#[trigger] x.is_at(t, r, i)) implies x.left(w, k, i) == (x.xs[3].at)(
            x.chip,
            i,
        ) by {
            lemma_row_at(x, i, x.z.rows);
        }
    }
    assert(kernel_stores_numbers(w, call)) by {
        reveal(kernel_stores_numbers);
        assert forall|x: StoringCall, live: int, i: HloIndex, t: int, r: int|
            #![trigger x.before().tables_right(live), x.left(w, k, i), x.is_at(t, r, i)]
            may_store(x, w, call, live, i) && x.is_at(t, r, i) implies (x.new_number(
            i[3],
            t,
            i[4],
        ) matches HloNum::Real(n) ==> x.left(w, k, i) == HloNum::Held(Element::Bf16, n)) by {
            let u = row_at(x, i, x.z.rows);
            let s = request_of(x.before(), u, x.z.requests);
            lemma_a_row_of_the_call(x.before(), live, t, r);
            lemma_a_row_is_found(x, live, i, (t, r), x.z.rows);
            lemma_row_at(x, i, x.z.rows);
            assert(t == u) by {
                reveal(StoringCall::no_place_twice);
                assert(x.place_of_row(t, r) == x.place_of_row(u, s));
            }
        }
    }
}

/// And attends over that.
proof fn lemma_it_attends(w: RunStart, call: PinnedCall)
    requires
        w.kernels == known_kernels(w.decode),
    ensures
        kernel_attends_behind(w, call),
{
    reveal(kernel_attends_behind);
    reveal(known_kernels);
    let k = call.kernel();
    assert forall|x: StoringCall, live: int, t: int, r: int, h: int, e: int|
        #![trigger x.before().tables_right(live), x.before().is_row_of(t, r), x.given(w, call.kernel(), t, h, e)]
        w.exact && is_listed_with(call.kernel(), x.z.dim) && is_storing(call, x.z) && x.typed(call)
            && 0 <= x.chip < w.chips && x.before().tables_right(live) && x.no_place_twice()
            && x.no_place_was_there() && x.before().is_row_of(t, r) && x.before().query_known(t)
            && x.behind(w, call.kernel()).request_whole(w, r) && 0 <= h < x.z.heads && 0 <= e
            < x.z.dim implies x.given(w, call.kernel(), t, h, e) == HloNum::Real(
        x.behind(w, call.kernel()).attended(w, t, r)->0[h * x.z.dim + e],
    ) by {
        lemma_the_call(call, x);
        let pool = pool_left(x.xs);
        let c = x.over(pool);
        assert((w.kernels)(k, x.xs, 1) =~= pool.at);
        assert(x.behind(w, k) == c);
        lemma_same_tables(x, x.xs[3], pool, live);
        assert(c.is_row_of(t, r) && c.tables_right(live));
        assert(c.query_known(t)) by {
            reveal(PagedCall::query_known);
            assert forall|n: int| 0 <= n < c.z.heads * c.z.dim implies (#[trigger] c.asked(
                t,
                n,
            )) is Real by {
                assert(x.before().asked(t, n) is Real);
            }
        }
        lemma_known_row(c, w, live, (t, r), (h, e));
    }
}

// ---------------------------------------------------------------- For every call at once
/// **Every pinned call keeps to its statements** in every run whose kernels are the
/// reading's: what [`calls_keep`] says of the calls of one module.
///
/// **Whoever believes something more of a pinned kernel writes its line here with it**, or this
/// example would show less than is believed. A proof holds that: each belief is a line of
/// [`calls_keep`], and `lemma_a_modules_calls_keep` has all of them from here, so one without its
/// line here makes that lemma red.
#[verifier::opaque]
pub open spec fn every_call_keeps(rd: ByteReading) -> bool {
    forall|call: PinnedCall, w: RunStart|
        #![trigger kernel_attends(w, call)]
        #![trigger kernel_stores(w, call)]
        #![trigger kernel_attends_behind(w, call)]
        #![trigger kernel_attends_windowed(w, call)]
        #![trigger kernel_stores_windowed(w, call)]
        #![trigger kernel_attends_windowed_behind(w, call)]
        #![trigger kernel_does_the_step(w, call)]
        #![trigger kernel_adds_the_experts(w, call)]
        w.kernels == rd.kernels && w.decode == decoded_by(rd) ==> kernel_attends(w, call)
            && kernel_stores(w, call) && kernel_attends_behind(w, call) && kernel_attends_windowed(
            w,
            call,
        ) && kernel_stores_windowed(w, call) && kernel_attends_windowed_behind(w, call)
            && kernel_does_the_step(w, call) && kernel_adds_the_experts(w, call)
}

/// A recurrent layer's step is done as `known_step` says.
proof fn lemma_it_steps(w: RunStart, call: PinnedCall)
    requires
        w.kernels == known_kernels(w.decode),
    ensures
        kernel_does_the_step(w, call),
{
    if call.role is RecurrentStep {
        let k = call.kernel();
        assert(computes_the_step(w, k)) by {
            reveal(computes_the_step);
            reveal(known_kernels);
            assert forall|xs: Seq<HloValue>, n: int| xs.len() == 12 implies #[trigger] (w.kernels)(
                k,
                xs,
                n,
            ) == known_step(w.decode, xs, n) by {
                assert((w.kernels)(k, xs, n) =~= known_step(w.decode, xs, n));
            }
        }
    }
    lemma_a_kernel_does_the_step(w, call);
}

/// V4's experts are added up as `known_sum` says.
proof fn lemma_it_adds(w: RunStart, call: PinnedCall)
    requires
        w.kernels == known_kernels(w.decode),
    ensures
        kernel_adds_the_experts(w, call),
{
    if call.role is ExpertsTiled {
        let k = call.kernel();
        assert(computes_the_sum(w, k)) by {
            reveal(computes_the_sum);
            reveal(known_kernels);
            assert forall|xs: Seq<HloValue>| xs.len() == 10 implies #[trigger] (w.kernels)(k, xs, 0)
                == known_sum(xs) by {
                assert((w.kernels)(k, xs, 0) =~= known_sum(xs));
            }
        }
    }
    lemma_a_kernel_adds(w, call);
}

/// They do by the kernels above.
pub proof fn lemma_every_call_keeps(rd: ByteReading)
    requires
        rd.kernels == known_kernels(decoded_by(rd)),
    ensures
        every_call_keeps(rd),
{
    reveal(every_call_keeps);
    assert forall|call: PinnedCall, w: RunStart|
        #![trigger kernel_attends(w, call)]
        #![trigger kernel_stores(w, call)]
        #![trigger kernel_attends_behind(w, call)]
        #![trigger kernel_attends_windowed(w, call)]
        #![trigger kernel_stores_windowed(w, call)]
        #![trigger kernel_attends_windowed_behind(w, call)]
        #![trigger kernel_does_the_step(w, call)]
        #![trigger kernel_adds_the_experts(w, call)]
        w.kernels == rd.kernels && w.decode == decoded_by(rd) implies kernel_attends(w, call)
        && kernel_stores(w, call) && kernel_attends_behind(w, call) && kernel_attends_windowed(
        w,
        call,
    ) && kernel_stores_windowed(w, call) && kernel_attends_windowed_behind(w, call)
        && kernel_does_the_step(w, call) && kernel_adds_the_experts(w, call) by {
        lemma_it_reads(w, call);
        lemma_it_stores(w, call);
        lemma_it_attends(w, call);
        assert(computes_by_window(w, call.kernel())) by {
            reveal(computes_by_window);
            reveal(known_kernels);
        }
        lemma_it_keeps_by_window(w, call);
        lemma_it_steps(w, call);
        lemma_it_adds(w, call);
    }
}

/// So those of any module do.
pub proof fn lemma_a_modules_calls_keep(m: Module, rd: ByteReading)
    requires
        every_call_keeps(rd),
    ensures
        calls_keep(m, rd),
{
    reveal(every_call_keeps);
    reveal(calls_keep);
}

/// **Given nothing but bits they leave bits**: no number came in, so they name none.
pub proof fn lemma_known_kernels_fit(decode: spec_fn(Element, int) -> HloNum)
    ensures
        kernels_fit(known_kernels(decode)),
{
    let kernels = known_kernels(decode);
    reveal(known_kernels);
    assert forall|k: PinnedKernel, xs: Seq<HloValue>, n: int, c: int, i: HloIndex|
        (forall|j: int| 0 <= j < xs.len() ==> fits(#[trigger] xs[j])) implies fits_type(
        left_as(types_of(xs), n),
        #[trigger] kernels(k, xs, n)(c, i),
    ) by {
        if (k.role is AttendPaged && xs.len() == 7 && has_key_heads(xs, 3)) || (
        k.role is AttendPagedRead && xs.len() == 5 && has_key_heads(xs, 1)) {
            lemma_a_window_leaves_bits(decode, k, xs, n, (c, i));
        } else if k.role is AttendPaged && xs.len() == 7 {
            let x = StoringCall { z: sizes_given(xs, 3, 4), xs, chip: c };
            if n == 1 {
                lemma_a_pool_of_bits(x, i);
            } else if n == 0 {
                lemma_no_row_of_bits(x.over(pool_left(xs)), decode, i);
            }
        } else if k.role is AttendPagedRead && xs.len() == 5 && n == 0 {
            lemma_no_row_of_bits(PagedCall { z: sizes_given(xs, 1, 2), xs, chip: c }, decode, i);
        } else if k.role is RecurrentStep && xs.len() == 12 {
            assert(fits(xs[0]) && fits(xs[3]) && fits(xs[4]));
            lemma_known_step_fits(decode, xs, n, c, i);
        } else if k.role is ExpertsTiled && xs.len() == 10 && n == 0 {
            assert(fits(xs[0]));
            lemma_no_sum_of_bits(xs, c, i);
        }
    }
    reveal(kernels_fit);
}

/// A row's query is bits, so it is no numbers.
pub(crate) proof fn lemma_no_query_of_bits(x: PagedCall, t: int)
    requires
        fits(x.xs[0]) && has_tables(x),
    ensures
        !x.query_known(t),
{
    if x.query_known(t) {
        reveal(has_tables);
        vstd::arithmetic::mul::lemma_mul_strictly_positive(x.z.heads, x.z.dim);
        assert(x.asked(t, 0) is Real) by {
            reveal(PagedCall::query_known);
        }
        reveal(fits);
        assert(fits_type(
            x.xs[0].ty.element,
            (x.xs[0].at)(x.chip, seq![t, 0int / x.z.dim, 0int % x.z.dim]),
        ));
    }
}

/// So of the row nothing is said.
proof fn lemma_no_row_of_bits(x: PagedCall, decode: spec_fn(Element, int) -> HloNum, i: HloIndex)
    requires
        fits(x.xs[0]),
    ensures
        known_row(x, decode, i) is Unknown,
{
    if has_tables(x) {
        lemma_no_query_of_bits(x, i[0]);
    }
}

/// An element of the pool is its own bits, or nothing is said of it.
proof fn lemma_a_pool_of_bits(x: StoringCall, i: HloIndex)
    requires
        x.xs.len() == 7 && forall|j: int| 0 <= j < x.xs.len() ==> fits(#[trigger] x.xs[j]),
    ensures
        fits_type(Element::U16, known_pool(x, i)),
{
    assert(fits(x.xs[1]) && fits(x.xs[2]) && fits(x.xs[3]));
    reveal(fits);
    assert(fits_type(x.xs[3].ty.element, (x.xs[3].at)(x.chip, i)));
    reveal(known_pool);
    let t = row_at(x, i, x.z.rows);
    if t >= 0 && (i[3] == 0 || i[3] == 1) {
        let new = x.xs[1 + i[3]];
        assert(fits_type(new.ty.element, (new.at)(x.chip, seq![t, 0, i[4]])));
    }
}

/// **One model and one reading serve every module of a plan**, with these kernels: the tables are
/// read as they stand, every call keeps to its statements, and a compiled file has runs.
pub proof fn lemma_a_reading_for_all(
    m: Module,
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
) -> (r: (Sem, ByteReading))
    requires
        one_row_each(codecs),
    ensures
        reads_the_tables(r.0, r.1, ops, codecs) && every_call_keeps(r.1),
        f32_row_is_its_format(codecs, r.1),
        r.1.kernels == known_kernels(decoded_by(r.1)) && kernels_fit(r.1.kernels),
{
    let (sem, was) = lemma_the_conditions_can_hold(m, ops, codecs);
    let decode = decoded_by(was);
    let rd = ByteReading { kernels: known_kernels(decode), ..was };
    assert(decoded_by(rd) =~= decode);
    assert(reads_the_tables(sem, rd, ops, codecs)) by {
        reveal(reads_the_tables);
        reveal(reads_codecs);
        reveal(reads_by);
        assert forall|e: Element, b: Seq<u8>| #[trigger]
            element_of(rd, e, b) == element_of(was, e, b) by {}
    }
    assert(f32_row_is_its_format(codecs, rd)) by {
        reveal(f32_row_is_its_format);
    }
    lemma_every_call_keeps(rd);
    lemma_known_kernels_fit(decode);
    (sem, rd)
}

// verus-lint: allow(bytes): a text is bytes, as its digest takes them
/// The same where some module was checked, for the tables of that check have one row a format.
pub proof fn lemma_a_reading_for_checked(
    m: Module,
    text: Seq<u8>,
    c: ContractWire,
    ops: Seq<RegisteredSpecWire>,
    codecs: Seq<RegisteredSpecWire>,
) -> (r: (Sem, ByteReading))
    requires
        module_checked(m, text, c, ops, codecs),
    ensures
        reads_the_tables(r.0, r.1, ops, codecs) && every_call_keeps(r.1),
        f32_row_is_its_format(codecs, r.1),
        r.1.kernels == known_kernels(decoded_by(r.1)) && kernels_fit(r.1.kernels),
{
    assert(one_row_each(codecs)) by {
        reveal(module_checked);
    }
    lemma_a_reading_for_all(m, ops, codecs)
}

} // verus!
