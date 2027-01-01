//! **A row of the windowed attention's call has the operator's value** (`lemma_windowed_row`), over
//! the pool that the step's own store left: what [`crate::proofs::attention`] and
//! [`crate::proofs::attended`] show of the kernel with one key head, for one with several, a window
//! and a scale of its own ([`crate::proofs::attention_windowed`]).
//!
//! The slots, the places and what the launch says of them are those of [`ReadAfterStore`], whose
//! call is this one. New is what stands at a place: each half has all its key heads.
#[cfg(verus_keep_ghost)]
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, HloMeaning, RunStart};
use crate::proofs::{attention::ReadAfterStore, attention_windowed::WindowedCall};
#[cfg(verus_keep_ghost)]
use crate::proofs::{attended::*, attention::*, attention_windowed::*, rows::*, store::*};
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention_scaled::{attention_scaled_exact, rescaled_inputs};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{lemma_mul_is_commutative, lemma_mul_nonnegative},
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What stands at a place
/// **A windowed call behind the step's own store**, on one chip.
pub ghost struct WindowedBehind {
    /// The call; its pool is the one with the rows stored.
    pub x: WindowedCall,
    /// The store in front of it, and the same call by its tables.
    pub y: ReadAfterStore,
}

impl WindowedBehind {
    /// The two are of one call, and the pool that is stored into is the kernel's by its sizes.
    #[verifier::opaque]
    pub open spec fn one_call(self) -> bool {
        let (z, t) = (self.x.call.z, self.y.t);
        &&& self.y.call == self.x.call && t.element is U16 && t.shape.len() == 5
        &&& t.shape[0] == z.pages && t.shape[1] == z.page && t.shape[2] == 2
        &&& t.shape[3] == self.x.kv_heads && t.shape[4] == z.dim
        &&& 0 < z.page && 0 < z.dim && 0 < self.x.kv_heads
    }

    /// The call's pool is `left`, element by element: the kernel takes it as it lies.
    #[verifier::opaque]
    pub open spec fn reads(self, w: RunStart, left: HloMeaning) -> bool {
        let c = self.x.call;
        forall|i: PoolElement|
            inside(self.y.t.shape, i.index()) ==> #[trigger] (left(w).at)(c.chip, i.index()) == (
            c.xs[1].at)(c.chip, i.index())
    }

    /// Number `n` of the key (`half` 0) or the value (1) that the step computed for its row `t`.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn brought(self, w: RunStart, half: int, t: int, n: int) -> HloNum {
        let (from, chip) = (self.y.from, self.x.call.chip);
        if half == 0 {
            cell((from.keys)(w), chip, t, n)
        } else {
            cell((from.values)(w), chip, t, n)
        }
    }

    /// Number `e` of key head `g` of the key (`half` 0) or the value (1) at listed position `j` of
    /// request `r`, **as the contract has it**: an old one from the pool before the step, one of
    /// this step from the row that stands there.
    // verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
    pub open spec fn member(
        self,
        w: RunStart,
        (r, half): (int, int),
        j: int,
        (g, e): (int, int),
    ) -> HloNum {
        let (c, y) = (self.x.call, self.y);
        let bits = if j < y.had(r) {
            ((y.from.pool)(w).at)(c.chip, seq![c.listed(r, j / c.z.page), j % c.z.page, half, g, e])
        } else {
            self.brought(w, half, c.start(r) + (j - y.had(r)), g * c.z.dim + e)
        };
        rebitten(w.decode, bits, Element::U16, Element::Bf16)
    }

    /// The place of the pool that the call reads for it.
    spec fn place(self, (r, half): (int, int), j: int, (g, e): (int, int)) -> PoolElement {
        let c = self.x.call;
        PoolElement {
            page: c.listed(r, j / c.z.page),
            position: j % c.z.page,
            half,
            head: g,
            number: e,
        }
    }
}

/// **The call stands behind the step's own store**, whose promise is about `left`, by the facts of
/// the contract.
#[verifier::opaque]
pub open spec fn windowed_stands_behind(b: WindowedBehind, w: RunStart, left: HloMeaning) -> bool {
    let (y, places) = (b.y, b.y.t.shape[0] * b.y.t.shape[1]);
    &&& b.one_call() && stores(y.t, y.rows, y.from, left) && b.reads(w, left)
    &&& slots_asked((y.from.slots)(w), y.call.chip, y.live, places)
    &&& slots_asked_everywhere((y.from.slots)(w), w.chips, places)
    &&& y.one_step(w) && y.call.tables_right(y.live) && y.own_placed(w) && y.old_kept(w)
}

/// A listed position lies on a page of the pool.
proof fn lemma_on_a_page(c: PagedCall, live: int, r: int, j: int)
    requires
        c.tables_right(live) && 0 <= r < c.z.requests && 0 <= j < c.len(r) && 0 < c.z.page,
    ensures
        0 <= c.listed(r, j / c.z.page) < c.z.pages,
        0 <= j % c.z.page < c.z.page,
{
    let z = c.z;
    reveal(PagedCall::tables_right);
    assert(j < z.listed * z.page) by {
        reveal(PagedCall::lengths_right);
    }
    lemma_mod_bound(j, z.page);
    lemma_mul_is_commutative(z.listed, z.page);
    lemma_multiply_divide_lt(j, z.page, z.listed);
    lemma_div_pos_is_pos(j, z.page);
    reveal(PagedCall::pages_right);
}

/// The call reads that element of what the store left, and the store says what it is.
proof fn lemma_place_is_left(
    b: WindowedBehind,
    w: RunStart,
    left: HloMeaning,
    (r, half): (int, int),
    j: int,
    (g, e): (int, int),
)
    requires
        windowed_stands_behind(b, w, left),
        0 <= r < b.y.served && 0 <= half < 2 && 0 <= j < b.x.call.len(r),
        0 <= g < b.x.kv_heads && 0 <= e < b.x.call.z.dim,
    ensures
        ({
            let (c, y, i) = (b.x.call, b.y, b.place((r, half), j, (g, e)));
            &&& b.x.kept(w, (r, half), j, (g, e)) == rebitten(
                w.decode,
                (left(w).at)(c.chip, i.index()),
                Element::U16,
                Element::Bf16,
            )
            &&& i.slot(y.t) == y.pool_row(r, j) && 0 <= y.pool_row(r, j)
            &&& i.in_row(y.t) == g * c.z.dim + e
            &&& stored_at(y.t, y.rows, y.from, left, w, c.chip, i)
        }),
{
    let (c, y, i) = (b.x.call, b.y, b.place((r, half), j, (g, e)));
    reveal(windowed_stands_behind);
    reveal(WindowedBehind::one_call);
    assert(r < c.z.requests) by {
        reveal(ReadAfterStore::one_step);
    }
    lemma_on_a_page(c, y.live, r, j);
    assert(inside(y.t.shape, i.index())) by {
        reveal(inside);
    }
    lemma_mul_nonnegative(i.page, c.z.page);
    reveal(WindowedBehind::reads);
    reveal(stores);
}

/// **An old position is read as it was before the step**: no row of the step has its slot.
proof fn lemma_old_place(
    b: WindowedBehind,
    w: RunStart,
    left: HloMeaning,
    (r, half): (int, int),
    j: int,
    (g, e): (int, int),
)
    requires
        windowed_stands_behind(b, w, left),
        0 <= r < b.y.served && 0 <= half < 2 && 0 <= j < b.x.call.len(r) && j < b.y.had(r),
        0 <= g < b.x.kv_heads && 0 <= e < b.x.call.z.dim,
    ensures
        b.x.kept(w, (r, half), j, (g, e)) == b.member(w, (r, half), j, (g, e)),
{
    let (y, i) = (b.y, b.place((r, half), j, (g, e)));
    let (slots, c) = ((y.from.slots)(w), y.call.chip);
    lemma_place_is_left(b, w, left, (r, half), j, (g, e));
    reveal(windowed_stands_behind);
    assert(y.call == b.x.call) by {
        reveal(WindowedBehind::one_call);
    }
    assert forall|q: int| 0 <= q < y.rows implies #[trigger] index_at(slots, c, q) != HloNum::Int(
        i.slot(y.t),
    ) by {
        reveal(ReadAfterStore::one_step);
        reveal(slots_asked);
        reveal(slots_known);
        reveal(none_past);
        reveal(ReadAfterStore::old_kept);
        assert(y.slot(w, q) == slot_of(slots, c, q));
        assert(y.pool_row(r, j) == i.slot(y.t));
    }
    reveal(stored_at);
}

/// **A position of this step is read as the step stored it.**
proof fn lemma_own_place(
    b: WindowedBehind,
    w: RunStart,
    left: HloMeaning,
    (r, half): (int, int),
    j: int,
    (g, e): (int, int),
)
    requires
        windowed_stands_behind(b, w, left),
        0 <= r < b.y.served && 0 <= half < 2 && 0 <= j < b.x.call.len(r) && b.y.had(r) <= j,
        0 <= g < b.x.kv_heads && 0 <= e < b.x.call.z.dim,
    ensures
        b.x.kept(w, (r, half), j, (g, e)) == b.member(w, (r, half), j, (g, e)),
{
    let (y, i) = (b.y, b.place((r, half), j, (g, e)));
    let (slots, c) = ((y.from.slots)(w), y.call.chip);
    let q = y.call.start(r) + (j - y.had(r));
    lemma_place_is_left(b, w, left, (r, half), j, (g, e));
    reveal(windowed_stands_behind);
    assert(y.call == b.x.call) by {
        reveal(WindowedBehind::one_call);
    }
    reveal(ReadAfterStore::one_step);
    assert(y.call.rows_by_request(y.live)) by {
        reveal(PagedCall::tables_right);
    }
    lemma_starts_in_order(y.call, y.live, r);
    assert(y.live <= y.rows) by {
        reveal(PagedCall::rows_by_request);
    }
    assert(y.call.is_row_of(q, r) && y.call.position(q, r) == j);
    assert(index_at(slots, c, q) == HloNum::Int(i.slot(y.t))) by {
        reveal(slots_asked);
        reveal(slots_known);
        reveal(ReadAfterStore::own_placed);
        assert(y.slot(w, q) == y.pool_row(r, y.call.position(q, r)));
        assert(y.slot(w, q) == slot_of(slots, c, q));
    }
    reveal(stored_at);
}

/// **Behind the step's own store the call reads what the contract has**, at every listed position
/// of a live request.
pub proof fn lemma_windowed_reads(
    b: WindowedBehind,
    w: RunStart,
    left: HloMeaning,
    (r, half): (int, int),
    j: int,
    (g, e): (int, int),
)
    requires
        windowed_stands_behind(b, w, left),
        0 <= r < b.y.served && 0 <= half < 2 && 0 <= j < b.x.call.len(r),
        0 <= g < b.x.kv_heads && 0 <= e < b.x.call.z.dim,
    ensures
        b.x.kept(w, (r, half), j, (g, e)) == b.member(w, (r, half), j, (g, e)),
{
    if j < b.y.had(r) {
        lemma_old_place(b, w, left, (r, half), j, (g, e));
    } else {
        lemma_own_place(b, w, left, (r, half), j, (g, e));
    }
}

// ---------------------------------------------------------------- The row
/// The contract's words ask for what the kernel does, but for the format, which no value hangs on,
/// and for a mask that lets a query see every key where there is no window.
#[verifier::opaque]
pub open spec fn windowed_words_fit(words: Seq<nat>, x: WindowedCall) -> bool {
    &&& words.len() == 9 && words[0] == 1 && words[1] == x.call.z.heads && words[2] == x.kv_heads
    &&& words[3] == x.call.z.dim && words[6] == 0 && words[8] == x.divisor
    &&& if x.window == 0 {
        words[4] <= 1
    } else {
        words[4] == 2 && words[5] == x.window
    }
}

/// The keys or the values that row `t` of request `r` sees, as the contract has them.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn seen_by(b: WindowedBehind, w: RunStart, (t, r): (int, int), half: int) -> Seq<
    Tensor,
> {
    let (x, dim) = (b.x, b.x.call.z.dim);
    let first = x.sees_from(t, r);
    Seq::new(
        (x.call.position(t, r) - first + 1) as nat,
        |j: int|
            Seq::new(
                (x.kv_heads * dim) as nat,
                |n: int| real_of(b.member(w, (r, half), first + j, (n / dim, n % dim))),
            ),
    )
}

/// The operands of row `t` of request `r`, as the contract has them.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn windowed_taken_by(
    b: WindowedBehind,
    w: RunStart,
    q: HloMeaning,
    (t, r): (int, int),
) -> Seq<Seq<Tensor>> {
    seq![seq![row_of(q(w), b.x.call.chip, t)], seen_by(b, w, (t, r), 0), seen_by(b, w, (t, r), 1)]
}

/// A number of a key by its head and its place there.
proof fn lemma_by_key_head(heads: int, dim: int, n: int)
    requires
        0 < dim && 0 <= n < heads * dim,
    ensures
        0 <= n / dim < heads && 0 <= n % dim < dim,
{
    lemma_fundamental_div_mod(n, dim);
    lemma_mod_bound(n, dim);
    lemma_div_pos_is_pos(n, dim);
    lemma_mul_is_commutative(heads, dim);
    lemma_multiply_divide_lt(n, dim, heads);
}

/// What the call sees of one half is what the contract has of it.
proof fn lemma_same_seen(
    b: WindowedBehind,
    w: RunStart,
    left: HloMeaning,
    (t, r): (int, int),
    half: int,
)
    requires
        windowed_stands_behind(b, w, left),
        0 <= half < 2 && 0 <= r < b.y.served && b.x.call.is_row_of(t, r) && 0 <= b.x.window,
    ensures
        b.x.sees(w, (t, r), half) == seen_by(b, w, (t, r), half),
{
    let (x, c) = (b.x, b.x.call);
    let (mine, theirs, first) = (
        x.sees(w, (t, r), half),
        seen_by(b, w, (t, r), half),
        x.sees_from(t, r),
    );
    let wide = x.kv_heads * c.z.dim;
    assert(c.tables_right(b.y.live) && 0 < c.z.dim && 0 < x.kv_heads) by {
        reveal(windowed_stands_behind);
        reveal(WindowedBehind::one_call);
    }
    lemma_mul_nonnegative(x.kv_heads, c.z.dim);
    lemma_place_of_row(c, b.y.live, t, r);
    assert(0 <= first <= c.position(t, r));
    assert forall|j: int| 0 <= j < mine.len() implies mine[j] == theirs[j] by {
        assert(mine[j].len() == wide as nat && theirs[j].len() == wide as nat);
        assert forall|n: int| 0 <= n < wide implies #[trigger] mine[j][n] == theirs[j][n] by {
            lemma_by_key_head(x.kv_heads, c.z.dim, n);
            lemma_windowed_reads(b, w, left, (r, half), first + j, (n / c.z.dim, n % c.z.dim));
        }
        assert(mine[j] =~= theirs[j]);
    }
    assert(mine =~= theirs);
}

/// The operator has one value by the contract's words and by the kernel's, as long as a row.
proof fn lemma_windowed_words(words: Seq<nat>, x: WindowedCall, ins: Seq<Seq<Tensor>>)
    requires
        windowed_words_fit(words, x) && 0 <= x.window && 0 <= x.divisor && 0 <= x.kv_heads,
        0 <= x.call.z.heads && 0 <= x.call.z.dim && ins.len() == 3,
    ensures
        attention_scaled_exact(words, ins) == attention_scaled_exact(x.words(), ins),
        attention_scaled_exact(words, ins) matches Some(v) ==> v.len() == x.call.z.heads
            * x.call.z.dim,
{
    reveal(windowed_words_fit);
    let own = x.words();
    assert(rescaled_inputs(words, ins) == rescaled_inputs(own, ins));
    assert(same_sight(words.subrange(0, 8), own.subrange(0, 8))) by {
        reveal(same_sight);
    }
    lemma_same_sight(words.subrange(0, 8), own.subrange(0, 8), rescaled_inputs(words, ins));
}

/// **What row `t` of request `r` is to get is the operator's exact value** of the row's own query
/// and of the keys and values that it sees, as the contract has them: of any call that stands
/// behind the step's store, whichever kernel answers it.
pub(crate) proof fn lemma_windowed_attended(
    b: WindowedBehind,
    w: RunStart,
    left: HloMeaning,
    words: Seq<nat>,
    q: HloMeaning,
    (t, r): (int, int),
)
    requires
        0 < b.x.call.z.heads && 0 <= b.x.window && 0 < b.x.divisor,
        windowed_words_fit(words, b.x) && windowed_stands_behind(b, w, left),
        asks_rows(b.x.call, w, q) && b.x.call.is_row_of(t, r) && r < b.y.served,
    ensures
        ({
            let v = attention_scaled_exact(words, windowed_taken_by(b, w, q, (t, r)));
            &&& b.x.attended(w, t, r) == v
            &&& v matches Some(row) ==> row.len() == b.x.call.z.heads * b.x.call.z.dim
        }),
{
    let (x, c) = (b.x, b.x.call);
    let ins = windowed_taken_by(b, w, q, (t, r));
    assert(c.tables_right(b.y.live) && 0 < c.z.dim && 0 < x.kv_heads) by {
        reveal(windowed_stands_behind);
        reveal(WindowedBehind::one_call);
    }
    lemma_place_of_row(c, b.y.live, t, r);
    lemma_same_seen(b, w, left, (t, r), 0);
    lemma_same_seen(b, w, left, (t, r), 1);
    assert(c.query(t) == row_of(q(w), c.chip, t)) by {
        reveal(asks_rows);
        reveal(row_of);
        assert(c.query(t) =~= row_of(q(w), c.chip, t));
    }
    lemma_windowed_words(words, x, ins);
}

/// **What the call gives row `t` of request `r` is the operator's exact value** of the row's own
/// query and of the keys and values that it sees, as the contract has them. It rests on
/// `kernel_attends_windowed`, which is proved of no kernel.
pub proof fn lemma_windowed_row(
    b: WindowedBehind,
    w: RunStart,
    left: HloMeaning,
    call: PinnedCall,
    words: Seq<nat>,
    (q, out): (HloMeaning, HloMeaning),
    (t, r): (int, int),
)
    requires
        w.exact && 0 <= b.x.call.chip < w.chips,
        kernel_attends_windowed(w, call) && is_windowed(call, b.x) && b.x.typed(call),
        windowed_words_fit(words, b.x) && windowed_stands_behind(b, w, left),
        asks_rows(b.x.call, w, q) && gives_rows(b.x.call, w, call, out),
        b.x.call.is_row_of(t, r) && r < b.y.served,
        is_row(q(w), b.x.call.chip, t) && b.x.request_whole(w, r),
    ensures
        attention_scaled_exact(words, windowed_taken_by(b, w, q, (t, r))) matches Some(v)
            ==> is_row(out(w), b.x.call.chip, t) && row_of(out(w), b.x.call.chip, t) == v,
{
    let (x, c, z) = (b.x, b.x.call, b.x.call.z);
    let ins = windowed_taken_by(b, w, q, (t, r));
    assert(c.tables_right(b.y.live)) by {
        reveal(windowed_stands_behind);
        reveal(WindowedBehind::one_call);
    }
    assert(0 < z.heads && 0 < z.dim && 0 < x.kv_heads && 0 <= x.window && 0 < x.divisor) by {
        reveal(is_windowed);
    }
    lemma_place_of_row(c, b.y.live, t, r);
    lemma_windowed_attended(b, w, left, words, q, (t, r));
    assert(c.query_known(t)) by {
        reveal(PagedCall::query_known);
        reveal(asks_rows);
        reveal(is_row);
    }
    if let Some(v) = attention_scaled_exact(words, ins) {
        assert forall|n: int| 0 <= n < z.heads * z.dim implies #[trigger] cell(out(w), c.chip, t, n)
            == HloNum::Real(v[n]) by {
            let (h, e) = (n / z.dim, n % z.dim);
            lemma_by_key_head(z.heads, z.dim, n);
            lemma_fundamental_div_mod(n, z.dim);
            lemma_mul_is_commutative(z.dim, h);
            assert(c.given(w, call.kernel(), t, h, e) == HloNum::Real(v[h * z.dim + e])) by {
                reveal(kernel_attends_windowed);
                assert(x.window == x.window && x.divisor == x.divisor && x.kv_heads == x.kv_heads);
            }
            reveal(gives_rows);
        }
        reveal(gives_rows);
        reveal(is_row);
        reveal(row_of);
        assert(row_of(out(w), c.chip, t) =~= v);
    }
}

} // verus!
