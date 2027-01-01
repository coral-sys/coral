//! **A pinned attention with several key heads, a window and a scale of its own**: what is asked of
//! one that only reads. It is said of the texts of one list alone
//! ([`crate::calls::believed::sighted`]), and is proved of none of them: a hypothesis
//! (`kernel_attends_windowed`), never an assumption in code.
//!
//! The tables, a row's position and its query are those of [`PagedCall`]; new here is what the pool
//! has at a position and what a row sees of it. The length of a request is that of its **listed**
//! positions: with a window the pages that it left are not listed, and position 0 is the first of
//! the first listed page.
//!
//! - **The pool's order**: `[pages, page, 2, key heads, dim]`, the keys of all heads and then the
//!   values of all heads. With two key heads another order has the same type.
//! - **What a row sees**: of its request's listed positions the last `window` up to its own, or all
//!   up to its own where the window is 0.
//! - **The scale**: a score is divided by the root of `divisor`. The operator is
//!   `coral/attention-scaled`, which is `coral/attention` where the divisor is a head's length.
//!
//! **It speaks of a row only if every key and value of its request is a number** (`request_whole`),
//! at each listed position, **those before the row's window too**. The kernel gives such a position
//! the weight 0 and multiplies: 0 times a value that is no number is no number. Seen with the real
//! body at small sizes: a value of none, or an infinity, at the first place that had left the
//! window of every row took the numbers of 52 places; a key there took none. So without that
//! premise the hypothesis is false.
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::sighted::sight_of, PinnedCall};
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
use crate::proofs::attention::PagedCall;
#[cfg(verus_keep_ghost)]
use crate::proofs::{attended::sizes_of, rows::real_of};
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention_scaled::attention_scaled_exact;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// What one chip gives the kernel, and what the kernel makes of it. The operands are those of
/// [`PagedCall`], but that the pool is `[pages, page, 2, kv_heads, dim]`.
pub ghost struct WindowedCall {
    /// The call: its sizes, its operands and its chip.
    pub call: PagedCall,
    /// Key heads. As many query heads share one as there are query heads for each.
    pub kv_heads: int,
    /// How many positions a row sees at the most, its own among them; 0: all up to its own.
    pub window: int,
    /// A score is divided by the root of this number.
    pub divisor: int,
}

impl WindowedCall {
    /// Number `e` of key head `g` of the key (`half` 0) or the value (1) at listed position `j` of
    /// request `r`: the bits that the pool has at the page that the request's list names.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn kept(
        self,
        w: RunStart,
        (r, half): (int, int),
        j: int,
        (g, e): (int, int),
    ) -> HloNum {
        let c = self.call;
        let at = seq![c.listed(r, j / c.z.page), j % c.z.page, half, g, e];
        rebitten(w.decode, (c.xs[1].at)(c.chip, at), Element::U16, Element::Bf16)
    }

    /// The first listed position that row `t` of request `r` sees: the last `window` of those up to
    /// its own begin there, or all of them if there are no more.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn sees_from(self, t: int, r: int) -> int {
        let own = self.call.position(t, r);
        if self.window == 0 || own < self.window {
            0
        } else {
            own - self.window + 1
        }
    }

    /// The keys or the values that row `t` sees, one tensor a position, its key heads one behind
    /// the other, up to its own position.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn sees(self, w: RunStart, (t, r): (int, int), half: int) -> Seq<Tensor> {
        let (first, dim) = (self.sees_from(t, r), self.call.z.dim);
        Seq::new(
            (self.call.position(t, r) - first + 1) as nat,
            |j: int|
                Seq::new(
                    (self.kv_heads * dim) as nat,
                    |x: int| real_of(self.kept(w, (r, half), first + j, (x / dim, x % dim))),
                ),
        )
    }

    /// **Every key and value of request `r` is a number**, at each of its listed positions.
    #[verifier::opaque]
    pub open spec fn request_whole(self, w: RunStart, r: int) -> bool {
        forall|half: int, j: int, g: int, e: int|
            0 <= half < 2 && 0 <= j < self.call.len(r) && 0 <= g < self.kv_heads && 0 <= e
                < self.call.z.dim ==> (#[trigger] self.kept(w, (r, half), j, (g, e))) is Real
    }

    /// The operator's word for what a row sees: 1 all up to its own position, 2 the last ones
    /// there.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn mask(self) -> nat {
        if self.window == 0 {
            1
        } else {
            2
        }
    }

    /// The operator's words: one place an item, no marks, and the divisor.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn words(self) -> Seq<nat> {
        let (h, d) = (self.call.z.heads as nat, self.call.z.dim as nat);
        let (g, w) = (self.kv_heads as nat, self.window as nat);
        seq![1, h, g, d, self.mask(), w, 0, 0, self.divisor as nat]
    }

    /// **What row `t` of request `r` is to get**: the operator's exact value.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn attended(self, w: RunStart, t: int, r: int) -> Option<Tensor> {
        attention_scaled_exact(
            self.words(),
            seq![seq![self.call.query(t)], self.sees(w, (t, r), 0), self.sees(w, (t, r), 1)],
        )
    }

    /// The operands are of the types that the pinned call has.
    #[verifier::opaque]
    pub open spec fn typed(self, call: PinnedCall) -> bool {
        &&& self.call.xs.len() == call.inputs@.len()
        &&& forall|i: int|
            0 <= i < self.call.xs.len() ==> (#[trigger] self.call.xs[i]).ty
                == call.inputs@[i].spec()
    }
}

/// **The kernel is one of the list, for arrays of these sizes**: it reads, its operands have the
/// types of an attention over pages with these key heads, and its window and its divisor are those
/// that the list has for its text. What the call itself says of them is not read.
#[verifier::opaque]
pub open spec fn is_windowed(call: PinnedCall, x: WindowedCall) -> bool {
    let (z, g) = (x.call.z, x.kv_heads);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    &&& call.role is AttendPagedRead
    &&& 0 < z.heads && 0 < z.dim && 0 < z.page && 0 < g && z.heads == g * (z.heads / g)
    &&& shapes == seq![
        seq![z.rows, z.heads, z.dim],
        seq![z.pages, z.page, 2, g, z.dim],
        seq![z.requests, z.listed],
        seq![z.requests],
        seq![z.requests + 1],
    ]
    &&& sight_of(call.kernel()) matches Some(s) && x.window == s.window && x.divisor == s.divisor
        && 0 < s.divisor
}

/// **What is believed of the pinned kernel `call`, if its text is on the list**, in run `w`: for
/// each row that is one of a request's, with a query and a request of numbers, its result is the
/// operator's value for that row, on every chip. The result's number `[t, h, e]` is number
/// `h * dim + e` of the row.
///
/// Nothing is asked in the reading that says nothing of floats, since the kernel gives floats
/// alone.
#[verifier::opaque]
pub open spec fn kernel_attends_windowed(w: RunStart, call: PinnedCall) -> bool {
    forall|x: WindowedCall, live: int, t: int, r: int, h: int, e: int|
        #![trigger x.call.tables_right(live), x.call.is_row_of(t, r), x.call.given(w, call.kernel(), t, h, e), x.window, x.divisor, x.kv_heads]
        w.exact && is_windowed(call, x) && x.typed(call) && 0 <= x.call.chip < w.chips
            && x.call.tables_right(live) && x.call.is_row_of(t, r) && x.call.query_known(t)
            && x.request_whole(w, r) && 0 <= h < x.call.z.heads && 0 <= e < x.call.z.dim
            ==> x.call.given(w, call.kernel(), t, h, e) == HloNum::Real(
            x.attended(w, t, r)->0[h * x.call.z.dim + e],
        )
}

// ---------------------------------------------------------------- The condition can be met
/// The call as a kernel's types and its text have it.
pub(crate) open spec fn as_listed(call: PinnedCall, xs: Seq<HloValue>, chip: int) -> WindowedCall {
    let s = sight_of(call.kernel())->0;
    WindowedCall {
        call: PagedCall { z: sizes_of(call), xs, chip },
        kv_heads: call.inputs@[1].spec().shape[3] as int,
        window: s.window as int,
        divisor: s.divisor as int,
    }
}

/// The sizes, the window and the divisor of a call are those of its types and of the list.
pub(crate) proof fn lemma_as_listed(call: PinnedCall, x: WindowedCall)
    requires
        is_windowed(call, x),
    ensures
        x == as_listed(call, x.call.xs, x.call.chip),
{
    reveal(is_windowed);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    let (z, g) = (x.call.z, x.kv_heads);
    assert(shapes.len() == 5);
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
pub(crate) proof fn lemma_windowed_by_reading(
    x: WindowedCall,
    w: RunStart,
    o: RunStart,
    (t, r): (int, int),
)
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

// ---------------------------------------------------------------- Of no other kernel
/// **Of a kernel that is not on the list nothing is said**, whatever its call says of its window
/// and its scale.
pub proof fn lemma_of_an_unsighted_kernel_nothing_is_said(w: RunStart, call: PinnedCall)
    requires
        sight_of(call.kernel()) is None,
    ensures
        kernel_attends_windowed(w, call),
{
    reveal(kernel_attends_windowed);
    reveal(is_windowed);
}

/// **A text has one window and one divisor**, whatever two calls of it say: with the digest of one
/// that sees through a window nothing is believed of a call that is to see the whole text.
pub proof fn lemma_a_text_has_one_window(
    a: PinnedCall,
    b: PinnedCall,
    x: WindowedCall,
    y: WindowedCall,
)
    requires
        is_windowed(a, x) && is_windowed(b, y) && a.kernel() == b.kernel(),
    ensures
        x.window == y.window && x.divisor == y.divisor,
{
    reveal(is_windowed);
}

} // verus!
