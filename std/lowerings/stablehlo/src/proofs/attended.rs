//! **A row of the attention's call has the operator's value** (`lemma_row_attended`): from the
//! condition on the pinned kernel (`kernel_attends`), over the pool that the step's own store left.
//! The keys and values are those that the contract has, old rows and own ones
//! ([`crate::proofs::member_list`]).
//!
//! It speaks of a row only if all keys and values of its request up to its last position, those
//! that this step computes among them, are numbers (`request_whole`).
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::is_listed_with, PinnedCall};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, means, num::*, ops::*, RunStart, RunsOwn};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::lemma_place_of, attention::*, indices::*, member_list::*, rows::*, store::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::row;
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention::{
    all_see, attended, attention_exact, attention_fits, heads_of, marks_of, reach_of, seen, sees,
    KeySight,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row_ext, lemma_by_row_len};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{
    kernel_contract::Launch,
    memory::{Args, Mem},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_distributive_add_other_way,
        lemma_mul_is_commutative,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The words
/// **The contract's words ask for what the kernel does**: one place an item, one key head, no
/// window and no marks. The mask may let a query see every key or those up to its own place: the
/// keys end at the row's own position, so that is the same.
#[verifier::opaque]
pub open spec fn words_fit(words: Seq<nat>, z: PagedSizes) -> bool {
    &&& words.len() == 8 && words[0] == 1 && words[1] == z.heads && words[2] == 1
    &&& words[3] == z.dim && words[4] <= 1 && words[6] == 0
}

/// The words by which the condition on the kernel is said ([`PagedCall::attended`]).
// verus-lint: allow(no-new-open-spec): a name for the words of a statement
pub(crate) open spec fn kernels_words(z: PagedSizes) -> Seq<nat> {
    seq![1, z.heads as nat, 1, z.dim as nat, 1, 0, 0, 0]
}

/// A filter that admits every element changes nothing.
proof fn lemma_filter_all(s: Seq<nat>, f: spec_fn(nat) -> bool)
    requires
        forall|i: int| 0 <= i < s.len() ==> f(#[trigger] s[i]),
    ensures
        s.filter(f) == s,
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        let less = s.drop_last();
        assert forall|i: int| 0 <= i < less.len() implies f(#[trigger] less[i]) by {
            assert(less[i] == s[i]);
        }
        lemma_filter_all(less, f);
        assert(f(s[s.len() - 1]));
        assert(less.push(s.last()) =~= s);
    } else {
        assert(s.filter(f) =~= s);
    }
}

/// With one place an item, and no window or marks, the last member's query sees every key.
proof fn lemma_all_seen(r: KeySight, marks: Seq<Tensor>, m: nat)
    requires
        r.places == 1 && r.mask <= 1 && r.skip == 0,
    ensures
        seen(r, marks, m, 0) == Seq::new(m, |t: int| t as nat),
{
    reveal(seen);
    lemma_mul_basics(m as int);
    lemma_mul_basics(m - 1);
    let s = Seq::new(m * r.places, |t: int| t as nat);
    let f = |t: nat| sees(r, marks, m, 0, t);
    assert forall|i: int| 0 <= i < s.len() implies f(#[trigger] s[i]) by {
        assert((m - 1) * r.places == m - 1);
    }
    lemma_filter_all(s, f);
    assert(s =~= Seq::new(m, |t: int| t as nat));
}

/// **Two lists of words by which a query sees the same**: one place an item, the same heads, no
/// marks, and one window, or none in either. Then the mask may let a query see every key or those
/// up to its own place, since the keys end at its own.
#[verifier::opaque]
pub(crate) open spec fn same_sight(a: Seq<nat>, b: Seq<nat>) -> bool {
    &&& a.len() == 8 && b.len() == 8 && a[0] == 1 && a[6] == 0 && b[6] == 0
    &&& heads_of(a) == heads_of(b)
    &&& (a[4] <= 1 && b[4] <= 1) || (a[4] == b[4] && a[5] == b[5])
}

/// So the operator has one value by either, and as many numbers as a row.
pub(crate) proof fn lemma_same_sight(a: Seq<nat>, b: Seq<nat>, ins: Seq<Seq<Tensor>>)
    requires
        same_sight(a, b),
        ins.len() == 3,
    ensures
        attention_exact(a, ins) == attention_exact(b, ins),
        attention_exact(a, ins) matches Some(t) ==> t.len() == a[1] * a[3],
{
    reveal(same_sight);
    reveal(attention_exact);
    reveal(attention_fits);
    reveal(all_see);
    let (h, m) = (heads_of(a), ins[1].len());
    let (x, y) = (reach_of(a), reach_of(b));
    let marks = marks_of(a, ins);
    assert(marks == marks_of(b, ins));
    assert(attention_fits(a, ins) == attention_fits(b, ins));
    assert(seen(x, marks, m, 0) == seen(y, marks, m, 0)) by {
        if a[4] <= 1 {
            lemma_all_seen(x, marks, m);
            lemma_all_seen(y, marks, m);
        } else {
            assert(x == y);
        }
    }
    assert(all_see(x, marks, m) == all_see(y, marks, m)) by {
        assert(all_see(x, marks, m) ==> seen(x, marks, m, 0).len() > 0);
        assert(all_see(y, marks, m) ==> seen(y, marks, m, 0).len() > 0);
    }
    let width = h.heads * h.dim;
    let by = |r: KeySight|
        |p: nat| attended(h, row(ins[0][0], width, p), ins[1], ins[2], seen(r, marks, m, p));
    assert forall|p: nat| p < 1 implies #[trigger] by(x)(p) == by(y)(p) by {
        assert(p == 0);
    }
    lemma_by_row_ext(1, width, by(x), by(y));
    lemma_by_row_len(1, width, by(x));
    lemma_mul_basics(width as int);
}

/// The kernel's words are such for the contract's.
pub(crate) proof fn lemma_words(words: Seq<nat>, z: PagedSizes, ins: Seq<Seq<Tensor>>)
    requires
        words_fit(words, z),
        0 <= z.heads && 0 <= z.dim,
        ins.len() == 3,
    ensures
        attention_exact(words, ins) == attention_exact(kernels_words(z), ins),
        attention_exact(words, ins) matches Some(t) ==> t.len() == z.heads * z.dim,
{
    reveal(words_fit);
    assert(same_sight(words, kernels_words(z))) by {
        reveal(same_sight);
    }
    lemma_same_sight(words, kernels_words(z), ins);
}

// ---------------------------------------------------------------- What the emitter hands over
/// **The queries of the call are the rows of `q`**, each seen as its heads one behind the other.
#[verifier::opaque]
pub open spec fn asks_rows(c: PagedCall, w: RunStart, q: HloMeaning) -> bool {
    &&& q(w).ty.shape.len() == 2 && q(w).ty.shape[1] == c.z.heads * c.z.dim
    &&& float_format(q(w).ty.element)
    &&& forall|t: int, x: int|
        0 <= t < c.z.rows && 0 <= x < c.z.heads * c.z.dim ==> #[trigger] c.asked(t, x) == cell(
            q(w),
            c.chip,
            t,
            x,
        )
}

/// **`out` has the rows that the kernel gives**, a row's heads one behind the other.
#[verifier::opaque]
pub open spec fn gives_rows(c: PagedCall, w: RunStart, call: PinnedCall, out: HloMeaning) -> bool {
    &&& out(w).ty.shape.len() == 2 && out(w).ty.shape[1] == c.z.heads * c.z.dim
    &&& float_format(out(w).ty.element)
    &&& forall|t: int, x: int|
        0 <= t < c.z.rows && 0 <= x < c.z.heads * c.z.dim ==> #[trigger] cell(out(w), c.chip, t, x)
            == c.given(w, call.kernel(), t, x / c.z.dim, x % c.z.dim)
}

/// The operands are of the types that the pinned call has.
#[verifier::opaque]
pub open spec fn typed_for(c: PagedCall, call: PinnedCall) -> bool {
    &&& c.xs.len() == call.inputs@.len()
    &&& forall|i: int| 0 <= i < c.xs.len() ==> (#[trigger] c.xs[i]).ty == call.inputs@[i].spec()
}

/// **The call stands behind the step's own store**, whose promise is about `left`, by the facts of
/// the contract.
#[verifier::opaque]
pub open spec fn stands_behind(y: ReadAfterStore, w: RunStart, left: HloMeaning) -> bool {
    &&& stores(y.t, y.rows, y.from, left) && y.reads(w, left)
    &&& slots_asked((y.from.slots)(w), y.call.chip, y.live, y.t.shape[0] * y.t.shape[1])
    &&& slots_asked_everywhere((y.from.slots)(w), w.chips, y.t.shape[0] * y.t.shape[1])
    &&& y.one_step(w) && y.call.tables_right(y.live) && y.own_placed(w) && y.old_kept(w)
}

// ---------------------------------------------------------------- The row
/// The operands of row `t` of request `r`, as the contract has them.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn taken_by(y: ReadAfterStore, w: RunStart, q: HloMeaning, t: int, r: int) -> Seq<
    Seq<Tensor>,
> {
    let n = y.call.position(t, r) + 1;
    seq![
        seq![row_of(q(w), y.call.chip, t)],
        list_of(members(y, w, r, 0, n)),
        list_of(members(y, w, r, 1, n)),
    ]
}

/// The same where the row sees its request from position `from` on.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn taken_from(
    y: ReadAfterStore,
    w: RunStart,
    q: HloMeaning,
    (t, r): (int, int),
    from: int,
) -> Seq<Seq<Tensor>> {
    let n = y.call.position(t, r) + 1;
    seq![
        seq![row_of(q(w), y.call.chip, t)],
        list_of(members_from(y, w, (r, 0), (from, n))),
        list_of(members_from(y, w, (r, 1), (from, n))),
    ]
}

/// A row that sees all of it takes all.
pub(crate) proof fn lemma_taken_from_first(
    y: ReadAfterStore,
    w: RunStart,
    q: HloMeaning,
    (t, r): (int, int),
)
    ensures
        taken_from(y, w, q, (t, r), 0) == taken_by(y, w, q, t, r),
{
    lemma_from_the_first(y, w, (r, 0), y.call.position(t, r) + 1);
    lemma_from_the_first(y, w, (r, 1), y.call.position(t, r) + 1);
}

/// The kernel reads for row `t` just these.
pub(crate) proof fn lemma_same_operands(
    y: ReadAfterStore,
    w: RunStart,
    left: HloMeaning,
    q: HloMeaning,
    (t, r): (int, int),
)
    requires
        stands_behind(y, w, left),
        asks_rows(y.call, w, q),
        0 <= t < y.call.z.rows && y.call.is_row_of(t, r) && r < y.served,
        0 <= y.call.position(t, r) < y.call.len(r),
        0 <= y.call.z.dim,
    ensures
        seq![seq![y.call.query(t)], y.call.sees(w, t, r, 0), y.call.sees(w, t, r, 1)] == taken_by(
            y,
            w,
            q,
            t,
            r,
        ),
{
    reveal(ReadAfterStore::member);
    let (c, n) = (y.call, y.call.position(t, r) + 1);
    assert(c.query(t) == row_of(q(w), c.chip, t)) by {
        reveal(asks_rows);
        reveal(row_of);
        assert(c.query(t) =~= row_of(q(w), c.chip, t));
    }
    lemma_reads_as_extended(y, w, left);
    assert forall|half: int| 0 <= half < 2 implies #[trigger] c.sees(w, t, r, half) == list_of(
        members(y, w, r, half, n),
    ) by {
        reveal(stands_behind);
        reveal(list_of);
        reveal(ReadAfterStore::reads_as_extended);
        let l = members(y, w, r, half, n);
        let (mine, theirs) = (c.sees(w, t, r, half), list_of(l));
        assert(mine.len() == n && l.len() == n && theirs.len() == n);
        assert forall|j: int| 0 <= j < n implies #[trigger] mine[j] == theirs[j] by {
            assert(l[j].len() == c.z.dim as nat);
            assert(mine[j].len() == c.z.dim as nat && theirs[j].len() == c.z.dim as nat);
            assert forall|e: int| 0 <= e < c.z.dim implies #[trigger] mine[j][e]
                == theirs[j][e] by {
                assert(c.kept(w, r, half, j, e) == y.member(w, r, half, j, e));
                assert(l[j].get(e) == y.member(w, r, half, j, e));
            }
            assert(mine[j] =~= theirs[j]);
        }
        assert(mine =~= theirs);
    }
    assert(seq![seq![c.query(t)], c.sees(w, t, r, 0), c.sees(w, t, r, 1)] =~= taken_by(
        y,
        w,
        q,
        t,
        r,
    ));
}

/// **What the call gives row `t` of request `r` is the operator's exact value** of the row's own
/// query and of its request's keys and values up to its own position: `lowers_at` of the attention,
/// for its operands `taken_by`. It rests on `kernel_attends`, which is proved of no kernel.
pub proof fn lemma_row_attended(
    y: ReadAfterStore,
    w: RunStart,
    left: HloMeaning,
    call: PinnedCall,
    words: Seq<nat>,
    (q, out): (HloMeaning, HloMeaning),
    (t, r): (int, int),
)
    requires
        w.exact && 0 <= y.call.chip < w.chips,
        kernel_attends(w, call) && is_listed_with(call.kernel(), y.call.z.dim) && is_attention(
            call,
            y.call.z,
        ) && typed_for(y.call, call),
        words_fit(words, y.call.z),
        stands_behind(y, w, left),
        asks_rows(y.call, w, q) && gives_rows(y.call, w, call, out),
        y.call.is_row_of(t, r) && r < y.served,
        is_row(q(w), y.call.chip, t),
        y.call.request_whole(w, r),
    ensures
        attention_exact(words, taken_by(y, w, q, t, r)) matches Some(v) ==> is_row(
            out(w),
            y.call.chip,
            t,
        ) && row_of(out(w), y.call.chip, t) == v,
{
    let (c, z) = (y.call, y.call.z);
    let ins = taken_by(y, w, q, t, r);
    assert(c.tables_right(y.live)) by {
        reveal(stands_behind);
    }
    assert(0 < z.heads && 0 < z.dim) by {
        reveal(is_attention);
    }
    lemma_place_of_row(c, y.live, t, r);
    lemma_same_operands(y, w, left, q, (t, r));
    lemma_words(words, z, ins);
    assert(c.attended(w, t, r) == attention_exact(words, ins));
    assert(c.query_known(t)) by {
        reveal(PagedCall::query_known);
        reveal(asks_rows);
        reveal(is_row);
    }
    if let Some(v) = attention_exact(words, ins) {
        assert forall|x: int| 0 <= x < z.heads * z.dim implies #[trigger] cell(out(w), c.chip, t, x)
            == HloNum::Real(v[x]) by {
            let (h, e) = (x / z.dim, x % z.dim);
            lemma_fundamental_div_mod(x, z.dim);
            lemma_mod_bound(x, z.dim);
            lemma_div_pos_is_pos(x, z.dim);
            lemma_mul_is_commutative(z.heads, z.dim);
            lemma_mul_is_commutative(z.dim, h);
            lemma_multiply_divide_lt(x, z.dim, z.heads);
            assert(c.given(w, call.kernel(), t, h, e) == HloNum::Real(v[h * z.dim + e])) by {
                reveal(kernel_attends);
                reveal(typed_for);
            }
            reveal(gives_rows);
        }
        reveal(gives_rows);
        reveal(is_row);
        reveal(row_of);
        assert(row_of(out(w), c.chip, t) =~= v);
    }
}

/// A row of a request is one of the kernel's, at a position that the request has.
pub(crate) proof fn lemma_place_of_row(c: PagedCall, live: int, t: int, r: int)
    requires
        c.tables_right(live),
        c.is_row_of(t, r),
    ensures
        0 <= t < c.z.rows,
        0 <= c.position(t, r) < c.len(r),
{
    reveal(PagedCall::tables_right);
    lemma_starts_in_order(c, live, r);
    assert(live <= c.z.rows) by {
        reveal(PagedCall::rows_by_request);
    }
    reveal(PagedCall::lengths_right);
}

// ---------------------------------------------------------------- The call in the text
/// The arrays that an attention over pages takes, by what they are.
pub ghost struct AttentionArrays {
    /// Each row's query, its heads one behind the other.
    pub queries: HloMeaning,
    /// The pool, `[pages, page, 2, 1, dim]`.
    pub pool: HloMeaning,
    /// Each request's pages.
    pub pages: HloMeaning,
    /// Each request's length.
    pub lens: HloMeaning,
    /// Each request's first row.
    pub starts: HloMeaning,
}

/// The sizes of a kernel, by the types that it takes.
// verus-lint: allow(no-new-open-spec): the sizes by name, which each proof about a call unfolds
pub open spec fn sizes_of(call: PinnedCall) -> PagedSizes {
    let of = |i: int| call.inputs@[i].spec().shape;
    PagedSizes {
        rows: of(0)[0] as int,
        heads: of(0)[1] as int,
        dim: of(0)[2] as int,
        pages: of(1)[0] as int,
        page: of(1)[1] as int,
        requests: of(2)[0] as int,
        listed: of(2)[1] as int,
    }
}

/// What the kernel is given: the queries by their heads, and the pool in the kernel's order.
// verus-lint: allow(no-new-open-spec): the operands by name, which each proof about a call unfolds
pub open spec fn handed(call: PinnedCall, x: AttentionArrays) -> Seq<HloMeaning> {
    seq![
        means::reshape(x.queries, call.inputs@[0].spec()),
        means::reshape(x.pool, call.inputs@[1].spec()),
        x.pages,
        x.lens,
        x.starts,
    ]
}

/// The call on chip `chip`, in run `w`.
// verus-lint: allow(no-new-open-spec): the call by name, which each proof about it unfolds
pub open spec fn the_call(
    call: PinnedCall,
    x: AttentionArrays,
    w: RunStart,
    chip: int,
) -> PagedCall {
    PagedCall { z: sizes_of(call), xs: means::all_in(handed(call, x), w), chip }
}

/// The type of a pool that a kernel of these sizes reads.
// verus-lint: allow(no-new-open-spec): a type by name
pub open spec fn pool_for(call: PinnedCall) -> Ty {
    let s = call.inputs@[1].spec().shape;
    Ty { element: Element::U16, shape: seq![s[0], s[1], 2, 1, s[4]] }
}

/// The type of the queries, and of what comes back.
// verus-lint: allow(no-new-open-spec): a type by name
pub open spec fn rows_of(call: PinnedCall) -> Ty {
    let s = call.inputs@[0].spec().shape;
    Ty { element: Element::Bf16, shape: seq![s[0], (s[1] * s[2]) as u64] }
}

/// The numbers are bf16, and a row's heads together are as many as are counted.
#[verifier::opaque]
pub open spec fn in_bf16(call: PinnedCall) -> bool {
    let (q, out) = (call.inputs@[0].spec(), call.outputs@[0].spec());
    &&& call.outputs@.len() == 1 && out == q
    &&& q.element is Bf16 && call.inputs@[1].spec().element is U16
    &&& q.shape.len() == 3 && q.shape[1] * q.shape[2] <= u64::MAX
}

/// **The text has the call there**: `call` is an attention of these sizes with the operator's
/// scale, for the contract's words, and `out` is what it gives for the arrays `x`.
#[verifier::opaque]
pub open spec fn calls_for(
    call: PinnedCall,
    words: Seq<nat>,
    x: AttentionArrays,
    out: HloMeaning,
) -> bool {
    &&& is_attention(call, sizes_of(call)) && words_fit(words, sizes_of(call)) && in_bf16(call)
    &&& typed_as(x.queries, rows_of(call)) && typed_as(x.pool, pool_for(call))
    &&& typed_as(x.pages, call.inputs@[2].spec()) && typed_as(x.lens, call.inputs@[3].spec())
        && typed_as(x.starts, call.inputs@[4].spec())
    &&& out == means::reshape(
        means::called(call.kernel(), handed(call, x), 0, call.outputs@[0].spec()),
        rows_of(call),
    )
}

/// The place of a number of a head: in the row of all heads, and by its head.
pub(crate) proof fn lemma_head_place(rows: u64, heads: u64, dim: u64, t: int, x: int)
    requires
        0 <= t < rows,
        0 <= x < heads * dim,
        heads * dim <= u64::MAX,
    ensures
        ({
            let (by_row, by_head) = (seq![rows, (heads * dim) as u64], seq![rows, heads, dim]);
            let i = seq![t, x / dim as int, x % dim as int];
            &&& unflat(by_row, flat(by_head, i)) == seq![t, x]
            &&& unflat(by_head, flat(by_row, seq![t, x])) == i
        }),
{
    let (by_row, by_head) = (seq![rows, (heads * dim) as u64], seq![rows, heads, dim]);
    let i = seq![t, x / dim as int, x % dim as int];
    lemma_split_row(heads, dim, x);
    assert(inside(by_head, i) && inside(by_row, seq![t, x])) by {
        reveal(inside);
    }
    assert(flat(by_head, i) == (t * heads + i[1]) * dim + i[2]) by {
        reveal_with_fuel(flat, 4);
        assert(by_head.drop_last() =~= seq![rows, heads] && i.drop_last() =~= seq![t, i[1]]);
        assert(seq![rows, heads].drop_last() =~= seq![rows] && seq![t, i[1]].drop_last() =~= seq![
            t,
        ]);
        assert(seq![rows].drop_last() =~= Seq::<u64>::empty());
    }
    lemma_two(rows, (heads * dim) as u64, t, x);
    lemma_mul_is_distributive_add_other_way(dim as int, t * heads, i[1]);
    lemma_mul_is_associative(t, heads as int, dim as int);
    lemma_place_of(by_head, i);
    lemma_place_of(by_row, seq![t, x]);
}

/// An element of the pool in the kernel's order, where a half and its one head are exchanged.
pub(crate) proof fn lemma_half_place(pages: u64, page: u64, dim: u64, i: HloIndex)
    requires
        inside(seq![pages, page, 2, 1, dim], i),
    ensures
        ({
            let (own, theirs) = (seq![pages, page, 2, 1, dim], seq![pages, page, 1, 2, dim]);
            unflat(own, flat(theirs, seq![i[0], i[1], i[3], i[2], i[4]])) == i
        }),
{
    let (own, theirs) = (seq![pages, page, 2, 1, dim], seq![pages, page, 1, 2, dim]);
    let at = seq![i[0], i[1], i[3], i[2], i[4]];
    reveal(inside);
    assert(i[3] == 0 && 0 <= i[2] < 2);
    assert(i =~= seq![i[0], i[1], i[2], i[3], i[4]]);
    let front = i[0] * page + i[1];
    assert(flat(own, i) == ((front * 2 + i[2]) * 1 + i[3]) * dim + i[4]) by {
        lemma_flat_five(own, i);
    }
    assert(flat(theirs, at) == ((front * 1 + i[3]) * 2 + i[2]) * dim + i[4]) by {
        lemma_flat_five(theirs, at);
    }
    assert((front * 2 + i[2]) * 1 + i[3] == (front * 1 + i[3]) * 2 + i[2]);
    lemma_place_of(own, i);
}

/// The place of an index of five.
pub(crate) proof fn lemma_flat_five(s: Seq<u64>, i: HloIndex)
    requires
        s.len() == 5 && i.len() == 5,
    ensures
        flat(s, i) == (((i[0] * s[1] + i[1]) * s[2] + i[2]) * s[3] + i[3]) * s[4] + i[4],
{
    let (s4, i4) = (s.drop_last(), i.drop_last());
    lemma_flat_four(s4, i4);
    reveal_with_fuel(flat, 1);
}

/// **What the call is given and gives**, on every chip over the exact reals: the queries' rows, the
/// pool's own elements, and rows that are the kernel's.
pub proof fn lemma_call_stands(
    call: PinnedCall,
    words: Seq<nat>,
    x: AttentionArrays,
    out: HloMeaning,
    w: RunStart,
    chip: int,
)
    requires
        calls_for(call, words, x, out),
        w.exact,
    ensures
        is_attention(call, sizes_of(call)) && words_fit(words, sizes_of(call)),
        typed_for(the_call(call, x, w, chip), call),
        asks_rows(the_call(call, x, w, chip), w, x.queries),
        gives_rows(the_call(call, x, w, chip), w, call, out),
        forall|y: ReadAfterStore| #[trigger]
            y.reads(w, x.pool) <== y.call == the_call(call, x, w, chip) && y.t == pool_for(call),
{
    reveal(calls_for);
    reveal(in_bf16);
    reveal(typed_as);
    let c = the_call(call, x, w, chip);
    let (qt, pt) = (call.inputs@[0].spec(), call.inputs@[1].spec());
    let (rows, heads, dim) = (qt.shape[0], qt.shape[1], qt.shape[2]);
    lemma_shapes(call);
    assert(typed_for(c, call)) by {
        reveal(typed_for);
        assert(c.xs[0].ty == qt && c.xs[1].ty == pt);
    }
    assert(asks_rows(c, w, x.queries)) by {
        reveal(asks_rows);
        assert forall|t: int, e: int|
            0 <= t < rows && 0 <= e < heads * dim implies #[trigger] c.asked(t, e) == cell(
            (x.queries)(w),
            chip,
            t,
            e,
        ) by {
            lemma_head_place(rows, heads, dim, t, e);
        }
    }
    let given = means::called(call.kernel(), handed(call, x), 0, call.outputs@[0].spec());
    assert(gives_rows(c, w, call, out)) by {
        reveal(gives_rows);
        assert forall|t: int, e: int| 0 <= t < rows && 0 <= e < heads * dim implies #[trigger] cell(
            out(w),
            chip,
            t,
            e,
        ) == c.given(w, call.kernel(), t, e / dim as int, e % dim as int) by {
            lemma_head_place(rows, heads, dim, t, e);
            assert((given(w).at)(chip, seq![t, e / dim as int, e % dim as int]) == c.given(
                w,
                call.kernel(),
                t,
                e / dim as int,
                e % dim as int,
            ));
        }
    }
    assert forall|y: ReadAfterStore|
        y.call == c && y.t == pool_for(call) implies #[trigger] y.reads(w, x.pool) by {
        lemma_call_reads(call, x, w, y);
    }
}

/// The kernel reads the pool's own elements, each half with its one head exchanged.
proof fn lemma_call_reads(call: PinnedCall, x: AttentionArrays, w: RunStart, y: ReadAfterStore)
    requires
        is_attention(call, sizes_of(call)) && in_bf16(call),
        typed_as(x.pool, pool_for(call)),
        w.exact,
        y.call == the_call(call, x, w, y.call.chip) && y.t == pool_for(call),
    ensures
        y.reads(w, x.pool),
{
    reveal(in_bf16);
    reveal(typed_as);
    reveal(ReadAfterStore::reads);
    lemma_shapes(call);
    let (c, pt) = (y.call, call.inputs@[1].spec());
    assert forall|i: PoolElement| inside(y.t.shape, i.index()) implies #[trigger] ((x.pool)(w).at)(
        c.chip,
        i.index(),
    ) == (c.xs[1].at)(c.chip, seq![i.page, i.position, i.head, i.half, i.number]) by {
        lemma_half_place(pt.shape[0], pt.shape[1], pt.shape[4], i.index());
    }
}

/// The shapes of a kernel that is an attention, by its sizes.
proof fn lemma_shapes(call: PinnedCall)
    requires
        is_attention(call, sizes_of(call)),
    ensures
        call.inputs@.len() == 5,
        ({
            let (q, p) = (call.inputs@[0].spec().shape, call.inputs@[1].spec().shape);
            &&& q == seq![q[0], q[1], q[2]] && p == seq![p[0], p[1], 1, 2, q[2]]
            &&& 0 < q[1] && 0 < q[2] && 0 < p[1]
        }),
{
    reveal(is_attention);
    let ints = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| call.inputs@[i].spec().shape);
    let all = shapes.map_values(|s: Seq<u64>| s.map_values(|n: u64| n as int));
    let (q, p) = (call.inputs@[0].spec().shape, call.inputs@[1].spec().shape);
    let z = sizes_of(call);
    assert(all.len() == 5 && shapes.len() == 5);
    assert(all[0] == ints(q) && all[0] == seq![z.rows, z.heads, z.dim]);
    assert(all[1] == ints(p) && all[1] == seq![z.pages, z.page, 1, 2, z.dim]);
    assert(ints(q).len() == 3 && ints(p).len() == 5);
    assert(ints(p)[2] == 1 && ints(p)[3] == 2 && ints(p)[4] == z.dim);
    assert(q =~= seq![q[0], q[1], q[2]]);
    assert(p =~= seq![p[0], p[1], 1, 2, q[2]]);
}

/// **The store is given the bits of the step's own numbers** (`bits_of`), if it is given the cast
/// of the node's value: that is what the emitter's `bits_as` makes, in both readings.
pub proof fn lemma_bits_of(new: HloMeaning, shape: Seq<u64>)
    requires
        typed_as(new, Ty { element: Element::Bf16, shape }),
    ensures
        bits_of(new, means::bits_as(new, Ty { element: Element::U16, shape })),
{
    reveal(typed_as);
    reveal(bits_of);
    let bits = means::bits_as(new, Ty { element: Element::U16, shape });
    assert forall|w: RunStart, c: int, i: int, e: int| #[trigger]
        cell(bits(w), c, i, e) == rebitten(
            w.decode,
            cell(new(w), c, i, e),
            Element::Bf16,
            Element::U16,
        ) by {
        assert(new(w).ty.element is Bf16);
    }
}

/// The types that the emitter's own checks give, as the statement has them.
pub(crate) proof fn lemma_kernels_types(call: PinnedCall)
    requires
        is_attention(call, sizes_of(call)) && in_bf16(call),
    ensures
        call.inputs@.len() == 5,
        ({
            let (q, p) = (call.inputs@[0].spec(), call.inputs@[1].spec());
            &&& q.shape == seq![q.shape[0], q.shape[1], q.shape[2]] && q.element is Bf16
            &&& p.shape == seq![p.shape[0], p.shape[1], 1, 2, q.shape[2]] && p.element is U16
            &&& call.outputs@.len() == 1 && call.outputs@[0].spec() == q
            &&& q.shape[1] * q.shape[2] <= u64::MAX && 0 < q.shape[1] && 0 < q.shape[2]
        }),
{
    reveal(in_bf16);
    lemma_shapes(call);
}

/// A kernel with these shapes, this role and this scale is an attention of its sizes.
pub(crate) proof fn lemma_is_attention(call: PinnedCall)
    requires
        call.role is AttendPagedRead,
        call.inputs@.len() == 5 && call.constants@.len() == 1,
        ({
            let s = |i: int| call.inputs@[i].spec().shape;
            &&& s(0).len() == 3 && s(1).len() == 5 && s(2).len() == 2 && s(3).len() == 1 && s(
                4,
            ).len() == 1
            &&& 0 < s(0)[1] && 0 < s(0)[2] && 0 < s(1)[1]
            &&& s(1)[2] == 1 && s(1)[3] == 2 && s(1)[4] == s(0)[2]
            &&& s(3)[0] == s(2)[0] && s(4)[0] == s(2)[0] + 1
            &&& call.constants@[0].0@ == "score_scale_squared"@
            &&& call.constants@[0].1 * s(0)[2] == call.constants@[0].2 && 0 < call.constants@[0].2
        }),
    ensures
        is_attention(call, sizes_of(call)),
{
    reveal(is_attention);
    let shapes = Seq::new(call.inputs@.len(), |i: int| call.inputs@[i].spec().shape);
    let z = sizes_of(call);
    let ints = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    assert(shapes.map_values(|s: Seq<u64>| s.map_values(|n: u64| n as int)) =~= seq![
        seq![z.rows, z.heads, z.dim],
        seq![z.pages, z.page, 1, 2, z.dim],
        seq![z.requests, z.listed],
        seq![z.requests],
        seq![z.requests + 1],
    ]) by {
        assert(ints(shapes[0]) =~= seq![z.rows, z.heads, z.dim]);
        assert(ints(shapes[1]) =~= seq![z.pages, z.page, 1, 2, z.dim]);
        assert(ints(shapes[2]) =~= seq![z.requests, z.listed]);
        assert(ints(shapes[3]) =~= seq![z.requests]);
        assert(ints(shapes[4]) =~= seq![z.requests + 1]);
    }
}

// ---------------------------------------------------------------- The condition can be met
/// Which number an integer's bits are, in the runs that read bytes as `rd` does.
// verus-lint: allow(no-new-open-spec): what `world` gives each run, by name
pub open spec fn decoded_by(rd: ByteReading) -> spec_fn(Element, int) -> HloNum {
    |e: Element, n: int| float_of(rd, e, bytes_of(n, width(e)))
}

/// The run of a launch reads bits so.
pub proof fn lemma_decoded(
    p: Program,
    rd: ByteReading,
    l: Launch,
    (args, m): (Args, Mem),
    exact: bool,
    own: RunsOwn,
)
    ensures
        world(p, rd, l, args, m, exact, own).decode == decoded_by(rd),
        world(p, rd, l, args, m, exact, own).kernels == rd.kernels,
{
    reveal(world);
    assert(world(p, rd, l, args, m, exact, own).decode =~= decoded_by(rd));
}

/// A run that decodes so; of the rest of it nothing is asked.
// verus-lint: allow(no-new-open-spec): the witness of another kernel names it
pub open spec fn some_run(decode: spec_fn(Element, int) -> HloNum) -> RunStart {
    RunStart {
        chips: 0,
        inputs: Seq::empty(),
        exact: true,
        decode,
        kernels: arbitrary(),
        own: arbitrary(),
    }
}

/// Of two requests that have a row in common, both are one.
pub(crate) proof fn lemma_one_request(c: PagedCall, live: int, t: int, r: int, q: int)
    requires
        c.rows_by_request(live),
        c.is_row_of(t, r) && c.is_row_of(t, q),
    ensures
        r == q,
{
    if r < q {
        lemma_starts_rise(c, live, r + 1, q);
    } else if q < r {
        lemma_starts_rise(c, live, q + 1, r);
    }
}

/// The last of the first `many` requests that begins no later than row `t`; the first, if none
/// does.
pub(crate) open spec fn request_at(c: PagedCall, t: int, many: int) -> int
    decreases many,
{
    if many <= 0 {
        0
    } else if c.start(many - 1) <= t {
        many - 1
    } else {
        request_at(c, t, many - 1)
    }
}

/// **It is the request that the row is of.**
pub(crate) proof fn lemma_request_at(c: PagedCall, live: int, t: int, r: int, many: int)
    requires
        c.rows_by_request(live),
        c.is_row_of(t, r) && r < many <= c.z.requests,
    ensures
        request_at(c, t, many) == r,
    decreases many,
{
    if r < many - 1 {
        lemma_starts_rise(c, live, r + 1, many - 1);
        lemma_request_at(c, live, t, r, many - 1);
    }
}

/// A later request begins no earlier.
pub(crate) proof fn lemma_starts_rise(c: PagedCall, live: int, a: int, b: int)
    requires
        c.rows_by_request(live),
        0 <= a <= b < c.z.requests,
    ensures
        c.start(a) <= c.start(b),
    decreases b - a,
{
    reveal(PagedCall::rows_by_request);
    if a < b {
        lemma_starts_rise(c, live, a, b - 1);
        assert(c.start(b - 1) <= c.start(b - 1 + 1));
    }
}

/// What a row is to get hangs on how the run reads bits, and on nothing else of it.
pub(crate) proof fn lemma_attended_by_reading(
    c: PagedCall,
    w: RunStart,
    o: RunStart,
    t: int,
    r: int,
)
    requires
        w.decode == o.decode,
    ensures
        c.attended(w, t, r) == c.attended(o, t, r),
{
    assert forall|half: int| #[trigger] c.sees(w, t, r, half) == c.sees(o, t, r, half) by {
        let (a, b) = (c.sees(w, t, r, half), c.sees(o, t, r, half));
        assert forall|j: int| 0 <= j < a.len() implies a[j] == b[j] by {
            assert(a[j] =~= b[j]);
        }
        assert(a =~= b);
    }
}

/// The sizes of a kernel are those of its types.
pub(crate) proof fn lemma_own_sizes(call: PinnedCall, z: PagedSizes)
    requires
        is_attention(call, z),
    ensures
        z == sizes_of(call),
{
    reveal(is_attention);
    let shapes = Seq::new(call.inputs@.len(), |i: int| call.inputs@[i].spec().shape);
    let all = shapes.map_values(|s: Seq<u64>| s.map_values(|n: u64| n as int));
    assert(all.len() == 5 && shapes.len() == 5);
    let ints = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    assert(all[0] == ints(shapes[0]) && all[1] == ints(shapes[1]) && all[2] == ints(shapes[2]));
    assert(all[0] == seq![z.rows, z.heads, z.dim]);
    assert(all[1] == seq![z.pages, z.page, 1, 2, z.dim]);
    assert(all[2] == seq![z.requests, z.listed]);
    let (q, p, l) = (shapes[0], shapes[1], shapes[2]);
    assert(ints(q).len() == 3 && ints(p).len() == 5 && ints(l).len() == 2);
    assert(ints(q)[0] == q[0] as int && ints(q)[1] == q[1] as int && ints(q)[2] == q[2] as int);
    assert(ints(p)[0] == p[0] as int && ints(p)[1] == p[1] as int);
    assert(ints(l)[0] == l[0] as int && ints(l)[1] == l[1] as int);
    let own = sizes_of(call);
    assert(q == call.inputs@[0].spec().shape && p == call.inputs@[1].spec().shape && l
        == call.inputs@[2].spec().shape);
    assert(own.rows == z.rows && own.heads == z.heads && own.dim == z.dim);
    assert(own.pages == z.pages && own.page == z.page);
    assert(own.requests == z.requests && own.listed == z.listed);
}

} // verus!
