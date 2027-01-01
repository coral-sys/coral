//! **An attention with key heads, a window and a scale of its own that also stores the step's
//! rows, as a text calls it** (`stores_windowed`): which arrays the pinned kernel is given and
//! what comes back, as [`crate::proofs::storing_call`] says it of the kernel with one key head. And
//! what follows of what is believed of it, in one run: what is stored of a row reads back as the
//! row's numbers (`lemma_windowed_left_back`), and the rows that come back are the operator's exact
//! values over the pool as the kernel leaves it (`lemma_windowed_storing_row`).
//!
//! The kernel takes the pool as it lies and gives it back so. The places of the rows and the pool
//! that comes back, element by element, are [`crate::proofs::windowed_stores`].
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::sighted::sight_of, PinnedCall};
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::*,
    attention::*,
    attention_stores::*,
    attention_windowed::*,
    attention_windowed_stores::*,
    member_list::reads_back,
    rows::*,
    store::*,
    storing_call::{gives_bf16_rows, StoringArrays},
    windowed_behind::*,
    windowed_stores::*,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::attention_scaled::attention_scaled_exact;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::lemma_mul_is_commutative,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The call in the text
/// What the kernel is given, in its order: the queries, the keys and the values by their heads, the
/// pool as it lies, and the tables.
pub(crate) open spec fn storing_lies(call: PinnedCall, x: StoringArrays) -> Seq<HloMeaning> {
    seq![
        means::reshape(x.queries, call.inputs@[0].spec()),
        means::reshape(x.keys, call.inputs@[1].spec()),
        means::reshape(x.values, call.inputs@[2].spec()),
        x.pool,
        x.pages,
        x.lens,
        x.starts,
    ]
}

/// The call on chip `chip` in run `w`, with the window and the scale of the list.
pub(crate) open spec fn storing_in(
    call: PinnedCall,
    x: StoringArrays,
    w: RunStart,
    chip: int,
) -> WindowedStoring {
    storing_as_listed(call, means::all_in(storing_lies(call, x), w), chip)
}

/// The same in each run.
pub(crate) open spec fn storing_runs(call: PinnedCall, x: StoringArrays, chip: int) -> StoringRuns {
    |w: RunStart| storing_in(call, x, w, chip)
}

/// The type of the step's keys, and of its values: a row has all key heads one behind the other.
pub(crate) open spec fn heads_of_rows(call: PinnedCall) -> Ty {
    let s = call.inputs@[1].spec().shape;
    Ty { element: Element::Bf16, shape: seq![s[0], (s[1] * s[2]) as u64] }
}

/// The type of the same rows as they are stored.
pub(crate) open spec fn rows_kept(call: PinnedCall) -> Ty {
    Ty { element: Element::U16, shape: heads_of_rows(call).shape }
}

/// What the contract's words are held against: the sizes of the call, its window and its scale.
pub(crate) open spec fn read_of(x: WindowedStoring) -> WindowedCall {
    WindowedCall {
        call: x.call.before(),
        kv_heads: x.kv_heads,
        window: x.window,
        divisor: x.divisor,
    }
}

/// The call and the words are such an attention's, whatever the arrays are: it is on the list, and
/// its window and its scale there are the ones that the words ask for.
#[verifier::opaque]
pub(crate) open spec fn fits_storing(call: PinnedCall, words: Seq<nat>) -> bool {
    &&& gives_bf16_rows(call) && is_pool(call.inputs@[3].spec())
    &&& call.inputs@[3].spec().element is U16
    &&& forall|xs: Seq<HloValue>, chip: int|
        is_windowed_storing(call, #[trigger] storing_as_listed(call, xs, chip))
            && windowed_words_fit(words, read_of(storing_as_listed(call, xs, chip)))
}

/// **The text has the call there**: `call` is a listed attention that also stores, for the
/// contract's words, and `out` and `left` are its rows and the pool that it gives back.
#[verifier::opaque]
pub(crate) open spec fn stores_windowed(
    call: PinnedCall,
    words: Seq<nat>,
    x: StoringArrays,
    (out, left): (HloMeaning, HloMeaning),
) -> bool {
    &&& fits_storing(call, words)
    &&& typed_as(x.queries, rows_of(call)) && typed_as(x.keys, heads_of_rows(call)) && typed_as(
        x.values,
        heads_of_rows(call),
    ) && typed_as(x.pool, call.inputs@[3].spec())
    &&& typed_as(x.pages, call.inputs@[4].spec()) && typed_as(x.lens, call.inputs@[5].spec())
        && typed_as(x.starts, call.inputs@[6].spec())
    &&& out == means::reshape(
        means::called(call.kernel(), storing_lies(call, x), 0, call.outputs@[0].spec()),
        rows_of(call),
    )
    &&& left == means::called(call.kernel(), storing_lies(call, x), 1, call.outputs@[1].spec())
}

/// The shapes that such a kernel takes, each as its list.
pub(crate) proof fn lemma_storing_shapes(call: PinnedCall, words: Seq<nat>)
    requires
        fits_storing(call, words),
    ensures
        call.inputs@.len() == 7 && call.outputs@.len() == 2,
        ({
            let of = |i: int| call.inputs@[i].spec();
            let (q, k, p, l) = (of(0), of(1), of(3), of(4).shape);
            &&& q.shape == seq![q.shape[0], q.shape[1], q.shape[2]] && q.element is Bf16
            &&& k.shape == seq![q.shape[0], p.shape[3], q.shape[2]] && k.element is Bf16
            &&& of(2) == k && p.element is U16
            &&& p.shape == seq![p.shape[0], p.shape[1], 2, p.shape[3], q.shape[2]]
            &&& l == seq![l[0], l[1]] && of(5).shape == seq![l[0]] && l[0] < u64::MAX
            &&& of(6).shape == seq![(l[0] + 1) as u64]
            &&& 0 < q.shape[1] && 0 < q.shape[2] && 0 < p.shape[1] && 0 < p.shape[3]
            &&& q.shape[1] * q.shape[2] <= u64::MAX && p.shape[3] * q.shape[2] <= u64::MAX
            &&& call.outputs@[0].spec() == q && call.outputs@[1].spec() == p
        }),
{
    reveal(fits_storing);
    reveal(gives_bf16_rows);
    reveal(is_pool);
    let x = storing_as_listed(call, Seq::empty(), 0);
    assert(is_windowed_storing(call, x));
    lemma_seven_shapes(call, x);
}

/// The seven shapes, by the sizes of such a call.
proof fn lemma_seven_shapes(call: PinnedCall, x: WindowedStoring)
    requires
        is_windowed_storing(call, x) && x.call.z == storing_sizes(call),
        x.kv_heads == call.inputs@[3].spec().shape[3],
    ensures
        call.inputs@.len() == 7,
        ({
            let of = |i: int| call.inputs@[i].spec().shape;
            let (q, k, p, l) = (of(0), of(1), of(3), of(4));
            &&& q == seq![q[0], q[1], q[2]] && k == seq![q[0], p[3], q[2]] && of(2) == k
            &&& p == seq![p[0], p[1], 2, p[3], q[2]] && l == seq![l[0], l[1]]
            &&& of(5) == seq![l[0]] && l[0] < u64::MAX && of(6) == seq![(l[0] + 1) as u64]
            &&& 0 < q[1] && 0 < q[2] && 0 < p[1] && 0 < p[3]
        }),
        call.inputs@[1].spec().element is Bf16 && call.inputs@[2].spec().element is Bf16,
{
    reveal(is_windowed_storing);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    let (z, g) = (x.call.z, x.kv_heads);
    let s = |i: int| call.inputs@[i].spec().shape;
    assert(shapes.len() == 7);
    assert(shapes[0] == of(s(0)) && shapes[1] == of(s(1)) && shapes[2] == of(s(2)) && shapes[3]
        == of(s(3)) && shapes[4] == of(s(4)) && shapes[5] == of(s(5)) && shapes[6] == of(s(6)));
    assert(of(s(0)) == seq![z.rows, z.heads, z.dim]);
    assert(of(s(1)) == seq![z.rows, g, z.dim] && of(s(2)) == seq![z.rows, g, z.dim]);
    assert(of(s(3)) == seq![z.pages, z.page, 2, g, z.dim]);
    assert(of(s(4)) == seq![z.requests, z.listed]);
    assert(of(s(5)) == seq![z.requests] && of(s(6)) == seq![z.requests + 1]);
    assert(of(s(0)).len() == 3 && of(s(1)).len() == 3 && of(s(2)).len() == 3 && of(s(3)).len() == 5
        && of(s(4)).len() == 2 && of(s(5)).len() == 1 && of(s(6)).len() == 1);
    assert(of(s(1))[0] == z.rows && of(s(1))[1] == g && of(s(1))[2] == z.dim);
    assert(of(s(2))[0] == z.rows && of(s(2))[1] == g && of(s(2))[2] == z.dim);
    assert(of(s(3))[1] == z.page && of(s(3))[2] == 2 && of(s(3))[4] == z.dim);
    assert(of(s(5))[0] == z.requests && of(s(6))[0] == z.requests + 1);
    assert(s(0) =~= seq![s(0)[0], s(0)[1], s(0)[2]]);
    assert(s(1) =~= seq![s(0)[0], s(3)[3], s(0)[2]] && s(2) =~= s(1));
    assert(s(3) =~= seq![s(3)[0], s(3)[1], 2, s(3)[3], s(0)[2]]);
    assert(s(4) =~= seq![s(4)[0], s(4)[1]] && s(5) =~= seq![s(4)[0]]);
    assert(s(6) =~= seq![(s(4)[0] + 1) as u64]);
}

/// **A call with these types, that the list has with a divisor, is such an attention** for words
/// that ask for the same.
pub(crate) proof fn lemma_fits_storing(call: PinnedCall, words: Seq<nat>)
    requires
        call.role is AttendPaged && call.inputs@.len() == 7 && gives_bf16_rows(call),
        is_pool(call.inputs@[3].spec()) && call.inputs@[3].spec().element is U16,
        call.inputs@[1].spec().element is Bf16 && call.inputs@[2].spec().element is Bf16,
        ({
            let s = |i: int| call.inputs@[i].spec().shape;
            &&& s(0).len() == 3 && 0 < s(0)[1] && 0 < s(0)[2]
            &&& s(1).len() == 3 && s(1)[0] == s(0)[0] && s(1)[1] == s(3)[3] && s(1)[2] == s(0)[2]
            &&& s(2) == s(1) && s(3).len() == 5 && 0 < s(3)[1] && 0 < s(3)[3]
            &&& s(3)[2] == 2 && s(3)[4] == s(0)[2] && s(0)[1] as int % s(3)[3] as int == 0
            &&& s(4).len() == 2 && s(5).len() == 1 && s(5)[0] == s(4)[0] && s(6).len() == 1
            &&& s(6)[0] == s(4)[0] + 1
            &&& sight_of(call.kernel()) matches Some(k) && 0 < k.divisor && {
                &&& words.len() == 9 && words[0] == 1 && words[1] == s(0)[1] && words[2] == s(3)[3]
                &&& words[3] == s(0)[2] && words[6] == 0 && words[8] == k.divisor
                &&& if k.window == 0 {
                    words[4] <= 1
                } else {
                    words[4] == 2 && words[5] == k.window
                }
            }
        }),
    ensures
        fits_storing(call, words),
{
    let s = |i: int| call.inputs@[i].spec().shape;
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    let (z, g) = (storing_sizes(call), s(3)[3] as int);
    lemma_fundamental_div_mod(z.heads, g);
    assert(shapes =~= seq![
        seq![z.rows, z.heads, z.dim],
        seq![z.rows, g, z.dim],
        seq![z.rows, g, z.dim],
        seq![z.pages, z.page, 2, g, z.dim],
        seq![z.requests, z.listed],
        seq![z.requests],
        seq![z.requests + 1],
    ]) by {
        assert(shapes[0] =~= seq![z.rows, z.heads, z.dim]);
        assert(shapes[1] =~= seq![z.rows, g, z.dim]);
        assert(shapes[2] =~= seq![z.rows, g, z.dim]);
        assert(shapes[3] =~= seq![z.pages, z.page, 2, g, z.dim]);
        assert(shapes[4] =~= seq![z.requests, z.listed]);
        assert(shapes[5] =~= seq![z.requests]);
        assert(shapes[6] =~= seq![z.requests + 1]);
    }
    assert forall|xs: Seq<HloValue>, chip: int|
        is_windowed_storing(call, #[trigger] storing_as_listed(call, xs, chip))
            && windowed_words_fit(words, read_of(storing_as_listed(call, xs, chip))) by {
        reveal(is_windowed_storing);
        reveal(windowed_words_fit);
    }
    reveal(fits_storing);
}

// ---------------------------------------------------------------- The call in one run
/// Its operands are of the kernel's types.
pub(crate) proof fn lemma_storing_typed(
    call: PinnedCall,
    words: Seq<nat>,
    x: StoringArrays,
    made: (HloMeaning, HloMeaning),
    w: RunStart,
    chip: int,
)
    requires
        stores_windowed(call, words, x, made),
    ensures
        ({
            let s = storing_in(call, x, w, chip);
            &&& is_windowed_storing(call, s) && windowed_words_fit(words, read_of(s))
            &&& s.call.typed(call) && s.call.xs.len() == 7 && s.call.xs[3] == (x.pool)(w)
            &&& s.call.xs[4] == (x.pages)(w) && s.call.xs[5] == (x.lens)(w)
            &&& s.call.xs[6] == (x.starts)(w)
        }),
{
    reveal(stores_windowed);
    lemma_storing_shapes(call, words);
    reveal(typed_as);
    let s = storing_in(call, x, w, chip);
    assert(is_windowed_storing(call, s) && windowed_words_fit(words, read_of(s))) by {
        reveal(fits_storing);
    }
    assert(s.call.typed(call)) by {
        reveal(StoringCall::typed);
        assert forall|i: int| 0 <= i < s.call.xs.len() implies (#[trigger] s.call.xs[i]).ty
            == call.inputs@[i].spec() by {
            assert(i == 0 || i == 1 || i == 2 || i == 3 || i == 4 || i == 5 || i == 6);
        }
    }
}

/// **What the call is asked and gives**, over the exact reals: the queries' rows, and rows that are
/// the kernel's.
pub(crate) proof fn lemma_storing_asked(
    call: PinnedCall,
    words: Seq<nat>,
    x: StoringArrays,
    (out, left): (HloMeaning, HloMeaning),
    w: RunStart,
    chip: int,
)
    requires
        stores_windowed(call, words, x, (out, left)) && w.exact,
    ensures
        ({
            let s = storing_in(call, x, w, chip).call;
            &&& asks_rows(s.behind(w, call.kernel()), w, x.queries)
            &&& out(w).ty.shape.len() == 2 && out(w).ty.shape[1] == s.z.heads * s.z.dim
            &&& float_format(out(w).ty.element)
            &&& forall|t: int, e: int|
                0 <= t < s.z.rows && 0 <= e < s.z.heads * s.z.dim ==> #[trigger] cell(
                    out(w),
                    chip,
                    t,
                    e,
                ) == s.given(w, call.kernel(), t, e / s.z.dim, e % s.z.dim)
        }),
{
    reveal(stores_windowed);
    lemma_storing_shapes(call, words);
    reveal(typed_as);
    let s = storing_in(call, x, w, chip).call;
    let behind = s.behind(w, call.kernel());
    let qt = call.inputs@[0].spec();
    let (rows, heads, dim) = (qt.shape[0], qt.shape[1], qt.shape[2]);
    assert(behind.xs[0] == s.xs[0]);
    assert(asks_rows(behind, w, x.queries)) by {
        reveal(asks_rows);
        assert forall|t: int, e: int|
            0 <= t < rows && 0 <= e < heads * dim implies #[trigger] behind.asked(t, e) == cell(
            (x.queries)(w),
            chip,
            t,
            e,
        ) by {
            lemma_head_place(rows, heads, dim, t, e);
        }
    }
    let given = means::called(call.kernel(), storing_lies(call, x), 0, qt);
    assert forall|t: int, e: int| 0 <= t < rows && 0 <= e < heads * dim implies #[trigger] cell(
        out(w),
        chip,
        t,
        e,
    ) == s.given(w, call.kernel(), t, e / dim as int, e % dim as int) by {
        lemma_head_place(rows, heads, dim, t, e);
        assert((given(w).at)(chip, seq![t, e / dim as int, e % dim as int]) == s.given(
            w,
            call.kernel(),
            t,
            e / dim as int,
            e % dim as int,
        ));
    }
}

/// The step's keys (`half` 0) or values, as the module has them.
pub(crate) open spec fn new_rows(x: StoringArrays, half: int) -> HloMeaning {
    if half == 0 {
        x.keys
    } else {
        x.values
    }
}

/// Number `e` of the key or the value of row `t` is the one that the module's own rows have.
proof fn lemma_new_by_heads(
    call: PinnedCall,
    words: Seq<nat>,
    x: StoringArrays,
    made: (HloMeaning, HloMeaning),
    (w, chip): (RunStart, int),
    (half, t, e): (int, int, int),
)
    requires
        stores_windowed(call, words, x, made) && w.exact && 0 <= half < 2,
        ({
            let s = storing_in(call, x, w, chip);
            0 <= t < s.call.z.rows && 0 <= e < s.kv_heads * s.call.z.dim
        }),
    ensures
        ({
            let s = storing_in(call, x, w, chip);
            let dim = s.call.z.dim;
            &&& s.new_number(half, t, (e / dim, e % dim)) == cell(new_rows(x, half)(w), chip, t, e)
            &&& new_rows(x, half)(w).ty.shape[1] == s.kv_heads * dim
        }),
{
    reveal(stores_windowed);
    lemma_storing_shapes(call, words);
    reveal(typed_as);
    let kt = call.inputs@[1].spec();
    lemma_head_place(kt.shape[0], kt.shape[1], kt.shape[2], t, e);
    let s = storing_in(call, x, w, chip).call;
    assert(s.xs[1] == (means::reshape(x.keys, call.inputs@[1].spec()))(w));
    assert(s.xs[2] == (means::reshape(x.values, call.inputs@[2].spec()))(w));
}

// ---------------------------------------------------------------- Behind the store
/// **The read behind a store of the rows as the kernel left them**, of one step with the call: the
/// store goes into the pool as it lies, and has the pool from before the step.
pub(crate) open spec fn reads_left(
    call: PinnedCall,
    x: StoringArrays,
    (w, chip): (RunStart, int),
    y: ReadAfterStore,
) -> bool {
    let (k, at) = (call.kernel(), storing_runs(call, x, chip));
    &&& y.call == at(w).call.behind(w, k) && y.t == call.inputs@[3].spec()
    &&& y.from.pool == x.pool && y.from.keys == windowed_rows_left(at, k, rows_kept(call), 0)
    &&& y.from.values == windowed_rows_left(at, k, rows_kept(call), 1)
}

/// So the kernel's statement speaks of it, in a launch that says of its slots what a step asks.
pub(crate) proof fn lemma_reads_left(
    call: PinnedCall,
    words: Seq<nat>,
    x: StoringArrays,
    made: (HloMeaning, HloMeaning),
    (w, chip): (RunStart, int),
    y: ReadAfterStore,
)
    requires
        stores_windowed(call, words, x, made) && 0 <= chip < w.chips,
        reads_left(call, x, (w, chip), y) && launch_says(y, w),
        ({
            let s = storing_in(call, x, w, chip);
            s.window > 0 ==> s.call.z.rows <= s.window
        }),
    ensures
        windowed_step(storing_in(call, x, w, chip), y, w, call),
{
    let (k, at) = (call.kernel(), storing_runs(call, x, chip));
    let s = storing_in(call, x, w, chip);
    lemma_storing_typed(call, words, x, made, w, chip);
    assert(fits_storing(call, words)) by {
        reveal(stores_windowed);
    }
    lemma_storing_shapes(call, words);
    assert(at(w) == s);
    assert(same_places(s.call, y, w, k)) by {
        reveal(same_places);
    }
    assert(y.call.tables_right(y.live)) by {
        reveal(launch_says);
    }
    lemma_windowed_one_step(at, y, w, (k, rows_kept(call)));
    reveal(windowed_step);
}

/// **What the kernel left of a row reads back as the row's numbers.**
pub(crate) proof fn lemma_windowed_left_back(
    call: PinnedCall,
    words: Seq<nat>,
    x: StoringArrays,
    made: (HloMeaning, HloMeaning),
    (w, chip): (RunStart, int),
    y: ReadAfterStore,
    ((t, r), half): ((int, int), int),
)
    requires
        stores_windowed(call, words, x, made) && w.exact && kernel_stores_windowed(w, call),
        reads_left(call, x, (w, chip), y) && windowed_step(
            storing_in(call, x, w, chip),
            y,
            w,
            call,
        ),
        y.call.is_row_of(t, r) && 0 <= half < 2,
    ensures
        reads_back(w, new_rows(x, half), half_of_store(y, half), (chip, t)),
        new_rows(x, half)(w).ty.shape[1] == storing_in(call, x, w, chip).kv_heads * storing_in(
            call,
            x,
            w,
            chip,
        ).call.z.dim,
{
    reveal(reads_back);
    let s = storing_in(call, x, w, chip);
    let (b, dim) = (s.call.before(), s.call.z.dim);
    let new = new_rows(x, half);
    lemma_may_store_windowed(s, y, w, call);
    assert(b.xs[4] == y.call.xs[4] && b.is_row_of(t, r));
    assert(0 <= t < s.call.z.rows) by {
        lemma_place_of_row(b, y.live, t, r);
    }
    assert(new(w).ty.shape[1] == s.kv_heads * dim) by {
        reveal(stores_windowed);
        lemma_storing_shapes(call, words);
        reveal(typed_as);
    }
    assert forall|e: int|
        0 <= e < new(w).ty.shape[1] && (#[trigger] cell(
            new(w),
            chip,
            t,
            e,
        )) is Real implies rebitten(
        w.decode,
        cell(half_of_store(y, half)(w), chip, t, e),
        Element::U16,
        Element::Bf16,
    ) == cell(new(w), chip, t, e) by {
        lemma_new_by_heads(call, words, x, made, (w, chip), (half, t, e));
        lemma_windowed_row_back(s, y, w, call, (t, r), (half, e));
        assert(left_for(y, w, half, t, e) == cell(half_of_store(y, half)(w), chip, t, e));
    }
}

/// What a store is given of the keys (`half` 0) or of the values.
pub(crate) open spec fn half_of_store(y: ReadAfterStore, half: int) -> HloMeaning {
    if half == 0 {
        y.from.keys
    } else {
        y.from.values
    }
}

/// **The rows that come back are the operator's exact values** over the pool as the kernel leaves
/// it, for a row whose query is numbers and whose request is whole there. It rests on
/// `kernel_attends_windowed_behind`, which is proved of no kernel.
pub(crate) proof fn lemma_windowed_storing_row(
    call: PinnedCall,
    words: Seq<nat>,
    x: StoringArrays,
    (out, given): (HloMeaning, HloMeaning),
    (w, chip): (RunStart, int),
    (b, left): (WindowedBehind, HloMeaning),
    (t, r): (int, int),
)
    requires
        stores_windowed(call, words, x, (out, given)) && w.exact,
        kernel_attends_windowed_behind(w, call),
        b.x == storing_in(call, x, w, chip).behind(w, call.kernel()) && b.y.call == b.x.call,
        windowed_step(storing_in(call, x, w, chip), b.y, w, call),
        windowed_stands_behind(b, w, left),
        b.x.call.is_row_of(t, r) && r < b.y.served && is_row((x.queries)(w), chip, t),
        b.x.request_whole(w, r),
    ensures
        attention_scaled_exact(words, windowed_taken_by(b, w, x.queries, (t, r))) matches Some(v)
            ==> is_row(out(w), chip, t) && row_of(out(w), chip, t) == v,
{
    let (k, s) = (call.kernel(), storing_in(call, x, w, chip));
    let (c, z, before) = (b.x.call, s.call.z, s.call.before());
    lemma_storing_typed(call, words, x, (out, given), w, chip);
    lemma_storing_asked(call, words, x, (out, given), w, chip);
    lemma_may_store_windowed(s, b.y, w, call);
    assert(0 < z.heads && 0 < z.dim && 0 < s.kv_heads && 0 <= s.window && 0 < s.divisor) by {
        reveal(is_windowed_storing);
    }
    assert(windowed_words_fit(words, b.x)) by {
        reveal(windowed_words_fit);
    }
    lemma_windowed_attended(b, w, left, words, x.queries, (t, r));
    assert(before.xs[4] == c.xs[4] && before.xs[3] == c.xs[3] && before.xs[0] == c.xs[0]);
    assert(before.is_row_of(t, r));
    lemma_place_of_row(before, b.y.live, t, r);
    assert(before.query_known(t)) by {
        reveal(PagedCall::query_known);
        reveal(asks_rows);
        reveal(is_row);
        assert forall|e: int| 0 <= e < z.heads * z.dim implies (#[trigger] before.asked(
            t,
            e,
        )) is Real by {
            assert(c.asked(t, e) == cell((x.queries)(w), chip, t, e));
        }
    }
    if let Some(v) = attention_scaled_exact(words, windowed_taken_by(b, w, x.queries, (t, r))) {
        assert forall|e: int| 0 <= e < z.heads * z.dim implies #[trigger] cell(out(w), chip, t, e)
            == HloNum::Real(v[e]) by {
            let (h, n) = (e / z.dim, e % z.dim);
            lemma_fundamental_div_mod(e, z.dim);
            lemma_mod_bound(e, z.dim);
            lemma_div_pos_is_pos(e, z.dim);
            lemma_mul_is_commutative(z.heads, z.dim);
            lemma_mul_is_commutative(z.dim, h);
            lemma_multiply_divide_lt(e, z.dim, z.heads);
            assert(s.call.given(w, k, t, h, n) == HloNum::Real(v[h * z.dim + n])) by {
                reveal(kernel_attends_windowed_behind);
                assert(s.rows_in_window());
            }
        }
        reveal(is_row);
        reveal(row_of);
        assert(row_of(out(w), chip, t) =~= v);
    }
}

} // verus!
