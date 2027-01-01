//! **A pinned attention for a step that holds whole pictures**: what is asked of one that only
//! reads. It is said of the texts of one list alone ([`crate::calls::believed::grouped`]), and is
//! proved of none of them: a hypothesis (`kernel_attends_grouped`), never an assumption in code.
//!
//! The pool, the tables, a row's position and its query are those of [`WindowedCall`]. New is one
//! table more, `high`, a word a row, and where a row's sight ends:
//!
//! - **A row of a picture sees all rows of its picture**, those behind it in the step too; a row of
//!   text sees up to its own. From where it sees is asked as before: with a window from the first
//!   of the last `window` positions up to the row's OWN, for a row of a picture too.
//! - **All of the step's keys and values are in the pool** that the call is given. The kernel
//!   stores nothing.
//! - **`high` is an end without an origin.** The kernel compares it between neighbours alone:
//!   neighbours of one request with the same word are one picture's rows. So it may count from the
//!   request's first position, while the lists begin later. The last row of a request ends where
//!   the request does, and that says from where the words of its rows count (`sees_to`).
//!
//! **What it may rest on** (`groups_right`), as the contract has it: a picture has `GROUP` rows and
//! stands whole in the step. The kernel does not look for this. It gives each run of rows a place
//! of its own, and has `RUNS_MORE` places more than requests: a step of `n` rows has at most
//! `n / GROUP` whole pictures, and each adds two runs at the most. With more runs than places rows
//! would come back without an answer, and nothing would say so; so the list's sizes are asked too
//! (`is_grouped`).
//!
//! **It speaks of a row only if every key and value of its request is a number**, at each listed
//! position, as before. In a picture all rows see all, so one place without a number takes all
//! rows of that picture.
#[cfg(verus_keep_ghost)]
use crate::calls::{
    believed::grouped::{group_sight_of, GROUP, RUNS_MORE},
    PinnedCall, PinnedKernel,
};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, KernelResults, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::{lemma_request_at, request_at, sizes_of, some_run},
    attention::PagedCall,
    rows::real_of,
};
use crate::proofs::attention_windowed::WindowedCall;
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention_scaled::attention_scaled_exact;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// What one chip gives the kernel, and what the kernel makes of it. The operands are those of
/// [`WindowedCall`], and behind them `high`, `[rows]`.
pub ghost struct GroupedCall {
    /// The call, its key heads, its window and its divisor.
    pub of: WindowedCall,
}

impl GroupedCall {
    /// The word of row `t` that says where its sight ends.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn high(self, t: int) -> int {
        self.of.call.entry(5, seq![t])
    }

    /// **The listed position behind the last one that row `t` of request `r` sees.** The words of a
    /// request's rows count from one place, and its last row ends with the request.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn sees_to(self, t: int, r: int) -> int {
        let c = self.of.call;
        self.high(t) - self.high(c.start(r + 1) - 1) + c.len(r)
    }

    /// The keys or the values that row `t` sees, one tensor a position, its key heads one behind
    /// the other: from where its window begins to where its picture ends.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn sees(self, w: RunStart, (t, r): (int, int), half: int) -> Seq<Tensor> {
        let (first, dim) = (self.of.sees_from(t, r), self.of.call.z.dim);
        Seq::new(
            (self.sees_to(t, r) - first) as nat,
            |j: int|
                Seq::new(
                    (self.of.kv_heads * dim) as nat,
                    |x: int| real_of(self.of.kept(w, (r, half), first + j, (x / dim, x % dim))),
                ),
        )
    }

    /// Row `t` of request `r` is the first of its picture, or a row of text: it begins the
    /// request's rows, or the row before it sees no further than itself.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn begins(self, t: int, r: int) -> bool {
        t == self.of.call.start(r) || self.sees_to(t - 1, r) == self.of.call.position(t, r)
    }

    /// Row `t` of request `r` sees itself and no position that its request has not; and if it sees
    /// further than itself, it is one of a picture of `GROUP` rows: the next row sees as far, and
    /// from the first one on there are just so many.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn group_right(self, t: int, r: int) -> bool {
        let (own, to) = (self.of.call.position(t, r), self.sees_to(t, r));
        &&& own < to <= self.of.call.len(r) && to - own <= GROUP
        &&& own + 1 < to ==> self.high(t + 1) == self.high(t)
        &&& own + 1 < to && self.begins(t, r) ==> to - own == GROUP
    }

    /// **What the kernel may rest on beside the tables**: `high` is integers, and each row of a
    /// request is as the contract says.
    #[verifier::opaque]
    pub open spec fn groups_right(self) -> bool {
        let c = self.of.call;
        &&& forall|i: HloIndex|
            inside(c.xs[5].ty.shape, i) ==> (#[trigger] (c.xs[5].at)(c.chip, i)) is Int
        &&& forall|t: int, r: int| #[trigger] c.is_row_of(t, r) ==> self.group_right(t, r)
    }

    /// The operator's words: one place an item, every key that it is given is asked, no marks, and
    /// the divisor. The operator knows no picture and no window: both stand in what it is given.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn words(self) -> Seq<nat> {
        let (h, d) = (self.of.call.z.heads as nat, self.of.call.z.dim as nat);
        seq![1, h, self.of.kv_heads as nat, d, 0, 0, 0, 0, self.of.divisor as nat]
    }

    /// **What row `t` of request `r` is to get**: the operator's exact value.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn attended(self, w: RunStart, t: int, r: int) -> Option<Tensor> {
        attention_scaled_exact(
            self.words(),
            seq![seq![self.of.call.query(t)], self.sees(w, (t, r), 0), self.sees(w, (t, r), 1)],
        )
    }
}

/// **The kernel is one of the list, for arrays of these sizes**: it reads, its operands have the
/// types of an attention over pages with these key heads and with a word a row behind them, its
/// window and its divisor are those that the list has for its text, and a step of so many rows has
/// no more whole pictures than the text has places for.
#[verifier::opaque]
pub open spec fn is_grouped(call: PinnedCall, x: GroupedCall) -> bool {
    let (z, g) = (x.of.call.z, x.of.kv_heads);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    &&& call.role is AttendRunsRead
    &&& 0 < z.heads && 0 < z.dim && 0 < z.page && 0 < g && z.heads == g * (z.heads / g)
    &&& shapes == seq![
        seq![z.rows, z.heads, z.dim],
        seq![z.pages, z.page, 2, g, z.dim],
        seq![z.requests, z.listed],
        seq![z.requests],
        seq![z.requests + 1],
        seq![z.rows],
    ]
    &&& group_sight_of(call.kernel()) matches Some(s) && x.of.window == s.window && x.of.divisor
        == s.divisor && 0 < s.divisor
    &&& 2 * (z.rows / GROUP as int) <= RUNS_MORE
}

/// **What is believed of the pinned kernel `call`, if its text is on the list**, in run `w`: for
/// each row that is one of a request's, with a query and a request of numbers, its result is the
/// operator's value for that row, on every chip. The result's number `[t, h, e]` is number
/// `h * dim + e` of the row.
///
/// Nothing is asked in the reading that says nothing of floats, since the kernel gives floats
/// alone.
#[verifier::opaque]
pub open spec fn kernel_attends_grouped(w: RunStart, call: PinnedCall) -> bool {
    forall|x: GroupedCall, live: int, t: int, r: int, h: int, e: int|
        #![trigger x.groups_right(), x.of.call.tables_right(live), x.of.call.is_row_of(t, r), x.of.call.given(w, call.kernel(), t, h, e)]
        w.exact && is_grouped(call, x) && x.of.typed(call) && 0 <= x.of.call.chip < w.chips
            && x.of.call.tables_right(live) && x.groups_right() && x.of.call.is_row_of(t, r)
            && x.of.call.query_known(t) && x.of.request_whole(w, r) && 0 <= h < x.of.call.z.heads
            && 0 <= e < x.of.call.z.dim ==> x.of.call.given(w, call.kernel(), t, h, e)
            == HloNum::Real(x.attended(w, t, r)->0[h * x.of.call.z.dim + e])
}

// ---------------------------------------------------------------- The condition can be met
/// The call as a kernel's types and its text have it.
pub(crate) open spec fn as_grouped(call: PinnedCall, xs: Seq<HloValue>, chip: int) -> GroupedCall {
    let s = group_sight_of(call.kernel())->0;
    GroupedCall {
        of: WindowedCall {
            call: PagedCall { z: sizes_of(call), xs, chip },
            kv_heads: call.inputs@[1].spec().shape[3] as int,
            window: s.window as int,
            divisor: s.divisor as int,
        },
    }
}

/// What a kernel gives that computes the operator for each row by itself.
spec fn right_grouped(call: PinnedCall, decode: spec_fn(Element, int) -> HloNum) -> KernelResults {
    |k: PinnedKernel, xs: Seq<HloValue>, n: int|
        |chip: int, i: HloIndex|
            {
                let x = as_grouped(call, xs, chip);
                let r = request_at(x.of.call, i[0], x.of.call.z.requests);
                HloNum::Real(
                    x.attended(some_run(decode), i[0], r)->0[i[1] * x.of.call.z.dim + i[2]],
                )
            }
}

/// The sizes, the window and the divisor of a call are those of its types and of the list.
pub(crate) proof fn lemma_as_grouped(call: PinnedCall, x: GroupedCall)
    requires
        is_grouped(call, x),
    ensures
        x == as_grouped(call, x.of.call.xs, x.of.call.chip),
{
    reveal(is_grouped);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    let (z, g) = (x.of.call.z, x.of.kv_heads);
    assert(shapes.len() == 6);
    let (q, p, l) = (
        call.inputs@[0].spec().shape,
        call.inputs@[1].spec().shape,
        call.inputs@[2].spec().shape,
    );
    assert(shapes[0] == of(q) && shapes[1] == of(p) && shapes[2] == of(l));
    assert(of(q) == seq![z.rows, z.heads, z.dim]);
    assert(of(p) == seq![z.pages, z.page, 2, g, z.dim]);
    assert(of(l) == seq![z.requests, z.listed]);
    assert(of(q).len() == 3 && of(p).len() == 5 && of(l).len() == 2);
    assert(of(q)[0] == q[0] as int && of(q)[1] == q[1] as int && of(q)[2] == q[2] as int);
    assert(of(p)[0] == p[0] as int && of(p)[1] == p[1] as int && of(p)[3] == p[3] as int);
    assert(of(l)[0] == l[0] as int && of(l)[1] == l[1] as int);
    assert(z == sizes_of(call));
}

/// What a row is to get hangs on how the run reads bits, and on nothing else of it.
proof fn lemma_grouped_by_reading(x: GroupedCall, w: RunStart, o: RunStart, (t, r): (int, int))
    requires
        w.decode == o.decode,
    ensures
        x.attended(w, t, r) == x.attended(o, t, r),
{
    assert forall|half: int| #[trigger] x.sees(w, (t, r), half) == x.sees(o, (t, r), half) by {
        let (a, b) = (x.sees(w, (t, r), half), x.sees(o, (t, r), half));
        assert forall|j: int| 0 <= j < a.len() implies a[j] == b[j] by {
            assert(a[j] =~= b[j]);
        }
        assert(a =~= b);
    }
}

/// **A kernel can keep to its condition**, for each reading of bytes: so the condition is no way to
/// promise nothing.
pub proof fn lemma_a_grouped_kernel_can_keep(
    call: PinnedCall,
    decode: spec_fn(Element, int) -> HloNum,
) -> (kernels: KernelResults)
    ensures
        forall|w: RunStart|
            w.kernels == kernels && w.decode == decode ==> #[trigger] kernel_attends_grouped(
                w,
                call,
            ),
{
    let kernels = right_grouped(call, decode);
    assert forall|w: RunStart|
        w.kernels == kernels && w.decode == decode implies #[trigger] kernel_attends_grouped(
        w,
        call,
    ) by {
        reveal(kernel_attends_grouped);
        assert forall|x: GroupedCall, live: int, t: int, r: int, h: int, e: int|
            #![trigger x.groups_right(), x.of.call.tables_right(live), x.of.call.is_row_of(t, r), x.of.call.given(w, call.kernel(), t, h, e)]
            is_grouped(call, x) && x.of.call.tables_right(live) && x.of.call.is_row_of(t, r) && 0
                <= h < x.of.call.z.heads && 0 <= e < x.of.call.z.dim implies x.of.call.given(
            w,
            call.kernel(),
            t,
            h,
            e,
        ) == HloNum::Real(x.attended(w, t, r)->0[h * x.of.call.z.dim + e]) by {
            lemma_as_grouped(call, x);
            reveal(PagedCall::tables_right);
            lemma_request_at(x.of.call, live, t, r, x.of.call.z.requests);
            lemma_grouped_by_reading(x, w, some_run(decode), (t, r));
            let i = seq![t, h, e];
            assert(i[0] == t && i[1] == h && i[2] == e);
        }
    }
    kernels
}

// ---------------------------------------------------------------- Of no other kernel
/// **Of a kernel that is not on the list nothing is said**, whatever its call says of itself.
pub proof fn lemma_of_an_unlisted_grouped_kernel_nothing_is_said(w: RunStart, call: PinnedCall)
    requires
        group_sight_of(call.kernel()) is None,
    ensures
        kernel_attends_grouped(w, call),
{
    reveal(kernel_attends_grouped);
    reveal(is_grouped);
}

/// Nor of a listed one for steps of more rows than it has places for the pictures of.
pub proof fn lemma_of_more_pictures_than_places_nothing_is_said(call: PinnedCall, x: GroupedCall)
    requires
        x.of.call.z.rows >= 5 * GROUP,
    ensures
        !is_grouped(call, x),
{
    reveal(is_grouped);
    vstd::arithmetic::div_mod::lemma_div_is_ordered(5 * GROUP, x.of.call.z.rows, GROUP as int);
}

} // verus!
