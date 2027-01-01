//! **A windowed attention that stores the step's rows itself**: what is asked of such a kernel.
//! They are asked of each call of a module whose text is checked
//! (`calls_keep`, `checked/unit/text.rs`). Here are the statements and an example of a kernel
//! that keeps them; that they speak of each listed text is
//! [`crate::proofs::cases::windowed_stores_says`]'s.
//!
//! It is [`crate::proofs::attention_stores`] for several key heads, a window and a scale of its
//! own. The tables, a row's place and which places have to differ are those of [`StoringCall`];
//! what a row is to get is `WindowedCall`'s, over the pool that comes back. Hypotheses, each
//! proved of no kernel, and never an assumption in code:
//! - `kernel_stores_windowed`: an element at no row's place comes back as it was, to the bit. One
//!   at the place of a row holds, read as a float, the number that the kernel was given for it. Of
//!   a number that is not known nothing is said.
//! - `kernel_attends_windowed_behind`: what `kernel_attends_windowed` says, over that pool.
//!
//! **No request may have more rows in the step than the window** (`rows_in_window`). The kernel
//! stores in its last block of queries, which begins to read a window before itself, so of a longer
//! prompt the first new rows are stored nowhere, without a word: on a chip 200 of 1,000 rows over a
//! window of 512, none of 512. It stands here in front of the arrow, so whoever uses the
//! statements has to show it of the step.
//!
//! A number below the smallest normal one may be 0 in the pool of a chip. That is a rounding, as at
//! every operator here, and claimed nowhere.
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::sighted::sight_of, PinnedCall, PinnedKernel};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
use crate::proofs::attention_stores::StoringCall;
#[cfg(verus_keep_ghost)]
use crate::proofs::{attention::*, attention_stores::*, attention_windowed::*};
use vstd::prelude::*;

verus! {

/// What one chip gives the kernel, and what the kernel makes of it. The operands are those of
/// [`StoringCall`], but that the keys and the values are `[rows, kv_heads, dim]` and the pool is
/// `[pages, page, 2, kv_heads, dim]`.
pub ghost struct WindowedStoring {
    /// The call: its sizes, its operands and its chip.
    pub call: StoringCall,
    /// Key heads.
    pub kv_heads: int,
    /// How many positions a row sees at the most, its own among them; 0: all up to its own.
    pub window: int,
    /// A score is divided by the root of this number.
    pub divisor: int,
}

impl WindowedStoring {
    /// The call that only reads, over the pool that kernel `k` gives back.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn behind(self, w: RunStart, k: PinnedKernel) -> WindowedCall {
        WindowedCall {
            call: self.call.behind(w, k),
            kv_heads: self.kv_heads,
            window: self.window,
            divisor: self.divisor,
        }
    }

    /// Number `e` of key head `g` of row `t`'s key (`half` 0) or value (1), as the kernel is given
    /// it.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn new_number(self, half: int, t: int, (g, e): (int, int)) -> HloNum {
        (self.call.xs[1 + half].at)(self.call.chip, seq![t, g, e])
    }

    /// **No request has more rows in the step than a row sees.**
    #[verifier::opaque]
    pub open spec fn rows_in_window(self) -> bool {
        let c = self.call.before();
        self.window > 0 ==> forall|r: int|
            0 <= r < c.z.requests ==> #[trigger] c.start(r + 1) - c.start(r) <= self.window
    }
}

/// **The kernel is one of the list, for arrays of these sizes**: it stores and attends, its
/// operands have the types of such a call with these key heads, and its window and its divisor are
/// those that the list has for its text. What the call itself says of them is not read.
#[verifier::opaque]
pub open spec fn is_windowed_storing(call: PinnedCall, x: WindowedStoring) -> bool {
    let (z, g) = (x.call.z, x.kv_heads);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    &&& call.role is AttendPaged
    &&& 0 < z.heads && 0 < z.dim && 0 < z.page && 0 < g && z.heads == g * (z.heads / g)
    &&& shapes == seq![
        seq![z.rows, z.heads, z.dim],
        seq![z.rows, g, z.dim],
        seq![z.rows, g, z.dim],
        seq![z.pages, z.page, 2, g, z.dim],
        seq![z.requests, z.listed],
        seq![z.requests],
        seq![z.requests + 1],
    ]
    &&& call.inputs@[1].spec().element == Element::Bf16 && call.inputs@[2].spec().element
        == Element::Bf16 && call.inputs@[3].spec().element == Element::U16
    &&& sight_of(call.kernel()) matches Some(s) && x.window == s.window && x.divisor == s.divisor
        && 0 < s.divisor
}

// ---------------------------------------------------------------- What is believed
/// What is asked before anything is said: the call is a listed kernel's, on a chip of the run, with
/// tables as the contract asks, no two rows have one place, and no request has more rows than the
/// window.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn may_store_windowed(
    x: WindowedStoring,
    w: RunStart,
    call: PinnedCall,
    live: int,
) -> bool {
    &&& is_windowed_storing(call, x) && x.call.typed(call) && 0 <= x.call.chip < w.chips
    &&& x.call.before().tables_right(live) && x.call.no_place_twice() && x.rows_in_window()
}

/// **The half that the bytes of a launch rest on**: where no row of a request has the place, the
/// element `[page, position, half, key head, number]` is the one that was there, to the bit.
#[verifier::opaque]
pub open spec fn windowed_keeps_the_rest(w: RunStart, call: PinnedCall) -> bool {
    forall|x: WindowedStoring, live: int, i: HloIndex|
        #![trigger x.call.before().tables_right(live), x.call.left(w, call.kernel(), i), x.rows_in_window()]
        may_store_windowed(x, w, call, live) && inside(x.call.xs[3].ty.shape, i) && (forall|
            t: int,
            r: int,
        |
            !#[trigger] x.call.is_at(t, r, i)) ==> x.call.left(w, call.kernel(), i) == (
        x.call.xs[3].at)(x.call.chip, i)
}

/// **The half about numbers**: at the place of a row the element holds, read as a float, the number
/// that the kernel was given for that row, if it is known.
#[verifier::opaque]
pub open spec fn windowed_stores_numbers(w: RunStart, call: PinnedCall) -> bool {
    forall|x: WindowedStoring, live: int, i: HloIndex, t: int, r: int|
        #![trigger x.call.before().tables_right(live), x.call.left(w, call.kernel(), i), x.call.is_at(t, r, i), x.rows_in_window()]
        may_store_windowed(x, w, call, live) && inside(x.call.xs[3].ty.shape, i) && x.call.is_at(
            t,
            r,
            i,
        ) ==> (x.new_number(i[2], t, (i[3], i[4])) matches HloNum::Real(n) ==> x.call.left(
            w,
            call.kernel(),
            i,
        ) == HloNum::Held(Element::Bf16, n))
}

/// **Believed of the pinned kernel `call`, in both readings: it stores the step's rows and nothing
/// else.** In the reading that knows no float the second half says nothing.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn kernel_stores_windowed(w: RunStart, call: PinnedCall) -> bool {
    windowed_keeps_the_rest(w, call) && windowed_stores_numbers(w, call)
}

/// **Believed of it beside that**: [`kernel_attends_windowed`], over the pool that comes back. As
/// with one key head it needs that no row is stored where a request of the step had a position
/// already: the kernel goes request by request, and the other may have been read before.
#[verifier::opaque]
pub open spec fn kernel_attends_windowed_behind(w: RunStart, call: PinnedCall) -> bool {
    forall|x: WindowedStoring, live: int, t: int, r: int, h: int, e: int|
        #![trigger x.call.before().tables_right(live), x.call.before().is_row_of(t, r), x.call.given(w, call.kernel(), t, h, e), x.rows_in_window()]
        w.exact && may_store_windowed(x, w, call, live) && x.call.no_place_was_there()
            && x.call.before().is_row_of(t, r) && x.call.before().query_known(t) && x.behind(
            w,
            call.kernel(),
        ).request_whole(w, r) && 0 <= h < x.call.z.heads && 0 <= e < x.call.z.dim ==> x.call.given(
            w,
            call.kernel(),
            t,
            h,
            e,
        ) == HloNum::Real(x.behind(w, call.kernel()).attended(w, t, r)->0[h * x.call.z.dim + e])
}

// ---------------------------------------------------------------- One kernel can keep all of it
/// The call as a kernel's types and its text have it.
pub(crate) open spec fn storing_as_listed(
    call: PinnedCall,
    xs: Seq<HloValue>,
    chip: int,
) -> WindowedStoring {
    let s = sight_of(call.kernel())->0;
    WindowedStoring {
        call: StoringCall { z: storing_sizes(call), xs, chip },
        kv_heads: call.inputs@[3].spec().shape[3] as int,
        window: s.window as int,
        divisor: s.divisor as int,
    }
}

/// The sizes, the window and the divisor of a call are those of its types and of the list.
pub(crate) proof fn lemma_storing_as_listed(call: PinnedCall, x: WindowedStoring)
    requires
        is_windowed_storing(call, x),
    ensures
        x == storing_as_listed(call, x.call.xs, x.call.chip),
{
    reveal(is_windowed_storing);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    let (z, g) = (x.call.z, x.kv_heads);
    assert(shapes.len() == 7);
    let (q, p, l) = (
        call.inputs@[0].spec().shape,
        call.inputs@[3].spec().shape,
        call.inputs@[4].spec().shape,
    );
    assert(shapes[0] == of(q) && shapes[3] == of(p) && shapes[4] == of(l));
    assert(of(q) == seq![z.rows, z.heads, z.dim]);
    assert(of(p) == seq![z.pages, z.page, 2, g, z.dim]);
    assert(of(l) == seq![z.requests, z.listed]);
    assert(of(q).len() == 3 && of(p).len() == 5 && of(l).len() == 2);
    assert(of(q)[0] == q[0] as int && of(q)[1] == q[1] as int && of(q)[2] == q[2] as int);
    assert(of(p)[0] == p[0] as int && of(p)[1] == p[1] as int && of(p)[3] == p[3] as int);
    assert(of(l)[0] == l[0] as int && of(l)[1] == l[1] as int);
    assert(z == storing_sizes(call));
}

/// **Of a kernel that is not on the list nothing is said**, whatever its call says of its window
/// and its scale.
pub proof fn lemma_of_an_unsighted_storing_kernel_nothing_is_said(w: RunStart, call: PinnedCall)
    requires
        sight_of(call.kernel()) is None,
    ensures
        kernel_stores_windowed(w, call) && kernel_attends_windowed_behind(w, call),
{
    reveal(windowed_keeps_the_rest);
    reveal(windowed_stores_numbers);
    reveal(kernel_attends_windowed_behind);
    reveal(is_windowed_storing);
}

} // verus!
