//! **An attention with key heads, a window and a scale of its own, as a text calls it**
//! (`calls_windowed`): which arrays the pinned kernel is given and what comes back, as
//! [`crate::proofs::attended`] says it of the kernel with one key head (`calls_for`).
//!
//! The kernel takes the pool as it lies. Its window and its scale are those that the signed list
//! has beside its digest ([`crate::calls::believed::sighted`]), and never the call's own word; the
//! contract's words are held against these (`windowed_words_fit`).
#[cfg(verus_keep_ghost)]
use crate::calls::{believed::sighted::sight_of, PinnedCall};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    attended::*, attention::PagedCall, attention_windowed::*, rows::*, store::*, windowed_behind::*,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod;
use vstd::prelude::*;

verus! {

/// What the kernel is given: the queries by their heads, and the pool as it lies.
// verus-lint: allow(no-new-open-spec): the operands by name, which each proof about a call unfolds
pub open spec fn handed_as_it_lies(call: PinnedCall, x: AttentionArrays) -> Seq<HloMeaning> {
    seq![means::reshape(x.queries, call.inputs@[0].spec()), x.pool, x.pages, x.lens, x.starts]
}

/// The call on chip `chip` in run `w`, by its sizes and its operands.
// verus-lint: allow(no-new-open-spec): the call by name, which each proof about it unfolds
pub open spec fn as_it_lies(
    call: PinnedCall,
    x: AttentionArrays,
    w: RunStart,
    chip: int,
) -> PagedCall {
    PagedCall { z: sizes_of(call), xs: means::all_in(handed_as_it_lies(call, x), w), chip }
}

/// The same call with the window and the scale of the list.
// verus-lint: allow(no-new-open-spec): the call by name, which each proof about it unfolds
pub open spec fn windowed_at(
    call: PinnedCall,
    x: AttentionArrays,
    w: RunStart,
    chip: int,
) -> WindowedCall {
    let s = sight_of(call.kernel())->0;
    WindowedCall {
        call: as_it_lies(call, x, w, chip),
        kv_heads: call.inputs@[1].spec().shape[3] as int,
        window: s.window as int,
        divisor: s.divisor as int,
    }
}

/// The call and the words are an attention's of these sizes, whatever the arrays are: it is on the
/// list, and its window and its scale there are the ones that the words ask for.
#[verifier::opaque]
pub open spec fn fits_windowed(call: PinnedCall, words: Seq<nat>) -> bool {
    &&& in_bf16(call) && is_pool(call.inputs@[1].spec())
    &&& forall|x: AttentionArrays, w: RunStart, chip: int|
        is_windowed(call, #[trigger] windowed_at(call, x, w, chip)) && windowed_words_fit(
            words,
            windowed_at(call, x, w, chip),
        )
}

/// A kernel with these types, that the list has with a divisor, is such an attention for words that
/// ask for the same.
pub(crate) proof fn lemma_fits_windowed(call: PinnedCall, words: Seq<nat>)
    requires
        call.role is AttendPagedRead && call.inputs@.len() == 5 && in_bf16(call),
        is_pool(call.inputs@[1].spec()),
        ({
            let s = |i: int| call.inputs@[i].spec().shape;
            &&& s(0).len() == 3 && s(1).len() == 5 && s(2).len() == 2 && s(3).len() == 1 && s(
                4,
            ).len() == 1
            &&& 0 < s(0)[1] && 0 < s(0)[2] && 0 < s(1)[1] && 0 < s(1)[3]
            &&& s(0)[1] as int % s(1)[3] as int == 0 && s(1)[2] == 2 && s(1)[4] == s(0)[2]
            &&& s(3)[0] == s(2)[0] && s(4)[0] == s(2)[0] + 1
            &&& sight_of(call.kernel()) matches Some(k) && 0 < k.divisor && {
                &&& words.len() == 9 && words[0] == 1 && words[1] == s(0)[1] && words[2] == s(1)[3]
                &&& words[3] == s(0)[2] && words[6] == 0 && words[8] == k.divisor
                &&& if k.window == 0 {
                    words[4] <= 1
                } else {
                    words[4] == 2 && words[5] == k.window
                }
            }
        }),
    ensures
        fits_windowed(call, words),
{
    let s = |i: int| call.inputs@[i].spec().shape;
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    let (z, g) = (sizes_of(call), s(1)[3] as int);
    lemma_fundamental_div_mod(z.heads, g);
    assert(shapes =~= seq![
        seq![z.rows, z.heads, z.dim],
        seq![z.pages, z.page, 2, g, z.dim],
        seq![z.requests, z.listed],
        seq![z.requests],
        seq![z.requests + 1],
    ]) by {
        assert(shapes[0] =~= seq![z.rows, z.heads, z.dim]);
        assert(shapes[1] =~= seq![z.pages, z.page, 2, g, z.dim]);
        assert(shapes[2] =~= seq![z.requests, z.listed]);
        assert(shapes[3] =~= seq![z.requests]);
        assert(shapes[4] =~= seq![z.requests + 1]);
    }
    assert forall|x: AttentionArrays, w: RunStart, chip: int|
        is_windowed(call, #[trigger] windowed_at(call, x, w, chip)) && windowed_words_fit(
            words,
            windowed_at(call, x, w, chip),
        ) by {
        reveal(is_windowed);
        reveal(windowed_words_fit);
    }
    reveal(fits_windowed);
}

/// **The text has the call there**: `call` is a listed attention of these sizes, for the contract's
/// words, and `out` is what it gives for the arrays `x`.
#[verifier::opaque]
pub open spec fn calls_windowed(
    call: PinnedCall,
    words: Seq<nat>,
    x: AttentionArrays,
    out: HloMeaning,
) -> bool {
    &&& fits_windowed(call, words)
    &&& typed_as(x.queries, rows_of(call)) && typed_as(x.pool, call.inputs@[1].spec())
    &&& typed_as(x.pages, call.inputs@[2].spec()) && typed_as(x.lens, call.inputs@[3].spec())
        && typed_as(x.starts, call.inputs@[4].spec())
    &&& out == means::reshape(
        means::called(call.kernel(), handed_as_it_lies(call, x), 0, call.outputs@[0].spec()),
        rows_of(call),
    )
}

/// The shapes of such a kernel, by its sizes.
pub(crate) proof fn lemma_windowed_shapes(call: PinnedCall, x: WindowedCall)
    requires
        is_windowed(call, x),
    ensures
        call.inputs@.len() == 5,
        x.call.z == sizes_of(call) && x.kv_heads == call.inputs@[1].spec().shape[3],
        ({
            let of = |i: int| call.inputs@[i].spec().shape;
            let (q, p, l) = (of(0), of(1), of(2));
            &&& q == seq![q[0], q[1], q[2]] && p == seq![p[0], p[1], 2, p[3], q[2]]
            &&& l == seq![l[0], l[1]] && of(3) == seq![l[0]] && l[0] < u64::MAX && of(4) == seq![
                (l[0] + 1) as u64,
            ]
            &&& 0 < q[1] && 0 < q[2] && 0 < p[1] && 0 < p[3]
        }),
{
    lemma_as_listed(call, x);
    reveal(is_windowed);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    let (z, g) = (x.call.z, x.kv_heads);
    let s = |i: int| call.inputs@[i].spec().shape;
    assert(shapes.len() == 5);
    assert(shapes[0] == of(s(0)) && shapes[1] == of(s(1)) && shapes[2] == of(s(2)) && shapes[3]
        == of(s(3)) && shapes[4] == of(s(4)));
    assert(of(s(0)) == seq![z.rows, z.heads, z.dim]);
    assert(of(s(1)) == seq![z.pages, z.page, 2, g, z.dim]);
    assert(of(s(2)) == seq![z.requests, z.listed]);
    assert(of(s(3)) == seq![z.requests] && of(s(4)) == seq![z.requests + 1]);
    assert(of(s(0)).len() == 3 && of(s(1)).len() == 5 && of(s(2)).len() == 2 && of(s(3)).len() == 1
        && of(s(4)).len() == 1);
    assert(of(s(1))[2] == 2 && of(s(1))[3] == g && of(s(1))[4] == z.dim);
    assert(of(s(3))[0] == z.requests && of(s(4))[0] == z.requests + 1 && of(s(2))[0] == z.requests);
    assert(of(s(0))[2] == z.dim && of(s(0))[1] == z.heads && of(s(1))[1] == z.page);
    assert(s(0) =~= seq![s(0)[0], s(0)[1], s(0)[2]]);
    assert(s(1) =~= seq![s(1)[0], s(1)[1], 2, s(1)[3], s(0)[2]]);
    assert(s(2) =~= seq![s(2)[0], s(2)[1]]);
    assert(s(3) =~= seq![s(2)[0]]);
    assert(s(4) =~= seq![(s(2)[0] + 1) as u64]);
}

/// **What the call is given and gives**, on every chip over the exact reals: the queries' rows, the
/// pool's own elements, and rows that are the kernel's.
pub proof fn lemma_windowed_stands(
    call: PinnedCall,
    words: Seq<nat>,
    x: AttentionArrays,
    out: HloMeaning,
    w: RunStart,
    chip: int,
)
    requires
        calls_windowed(call, words, x, out) && w.exact,
    ensures
        ({
            let c = windowed_at(call, x, w, chip);
            &&& is_windowed(call, c) && windowed_words_fit(words, c) && c.typed(call)
            &&& asks_rows(c.call, w, x.queries) && gives_rows(c.call, w, call, out)
        }),
{
    reveal(calls_windowed);
    reveal(fits_windowed);
    reveal(in_bf16);
    reveal(typed_as);
    let own = windowed_at(call, x, w, chip);
    let c = own.call;
    lemma_windowed_shapes(call, own);
    let (qt, pt) = (call.inputs@[0].spec(), call.inputs@[1].spec());
    let (rows, heads, dim) = (qt.shape[0], qt.shape[1], qt.shape[2]);
    assert(own.typed(call)) by {
        reveal(WindowedCall::typed);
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
    let given = means::called(
        call.kernel(),
        handed_as_it_lies(call, x),
        0,
        call.outputs@[0].spec(),
    );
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
}

/// **The kernel reads the pool as it lies.**
pub(crate) proof fn lemma_windowed_pool(
    call: PinnedCall,
    words: Seq<nat>,
    x: AttentionArrays,
    out: HloMeaning,
    w: RunStart,
    b: WindowedBehind,
)
    requires
        calls_windowed(call, words, x, out) && w.exact,
        b.x == windowed_at(call, x, w, b.x.call.chip) && b.y.call == b.x.call && b.y.t
            == call.inputs@[1].spec(),
    ensures
        b.one_call() && b.reads(w, x.pool),
{
    reveal(calls_windowed);
    reveal(fits_windowed);
    reveal(in_bf16);
    let c = b.x.call;
    lemma_windowed_shapes(call, b.x);
    assert(b.one_call()) by {
        reveal(WindowedBehind::one_call);
    }
    reveal(WindowedBehind::reads);
    assert(c.xs[1] == (x.pool)(w));
}

} // verus!
