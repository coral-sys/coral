//! **The call of the pinned attention that also stores the step's rows**, as the module makes it:
//! `stores_and_attends` says which kernel was given what, and which two values came of it, the rows
//! and the pool. What the kernel does is asked beside it, and proved of no kernel:
//! `kernel_stores` and `kernel_attends_behind` ([`super::attention_stores`]).
//!
//! The kernel is given no slots, and nothing here speaks of any: that the pool which comes back is
//! what the contract's slots ask for follows from the facts of the launch
//! (`attention_stores::lemma_stands_behind`).
#[cfg(verus_keep_ghost)]
use crate::calls::{CallRole, PinnedCall};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::means;
#[cfg(verus_keep_ghost)]
use crate::proofs::{attended::*, attention_stores::*, rows::typed_as};
use vstd::prelude::*;

verus! {

/// What the call is given, as the module has it.
pub ghost struct StoringArrays {
    /// Each row's query, its heads one behind the other.
    pub queries: HloMeaning,
    /// Each row's key, a row of floats.
    pub keys: HloMeaning,
    /// Each row's value, a row of floats.
    pub values: HloMeaning,
    /// The pool as it was before the step, `[pages, page, 2, 1, dim]`.
    pub pool: HloMeaning,
    /// Each request's pages.
    pub pages: HloMeaning,
    /// Each request's length, the step's rows counted.
    pub lens: HloMeaning,
    /// Each request's first row.
    pub starts: HloMeaning,
}

/// The kernel's operands, in its order and its shapes.
// verus-lint: allow(no-new-open-spec): the words of a note, which a reader has to see
pub open spec fn handed_to_store(call: PinnedCall, x: StoringArrays) -> Seq<HloMeaning> {
    seq![
        means::reshape(x.queries, call.inputs@[0].spec()),
        means::reshape(x.keys, call.inputs@[1].spec()),
        means::reshape(x.values, call.inputs@[2].spec()),
        means::reshape(x.pool, call.inputs@[3].spec()),
        x.pages,
        x.lens,
        x.starts,
    ]
}

/// The type of the pool in the module, before the call and behind it.
// verus-lint: allow(no-new-open-spec): the words of a note, which a reader has to see
pub open spec fn pool_kept(call: PinnedCall) -> Ty {
    let s = call.inputs@[3].spec().shape;
    Ty { element: Element::U16, shape: seq![s[0], s[1], 2, 1, s[4]] }
}

/// The type of the step's keys, and of its values.
// verus-lint: allow(no-new-open-spec): the words of a note, which a reader has to see
pub open spec fn new_rows_of(call: PinnedCall) -> Ty {
    let s = call.inputs@[0].spec().shape;
    Ty { element: Element::Bf16, shape: seq![s[0], s[2]] }
}

/// The kernel takes queries in bf16 and gives rows of the same type and a pool of the pool's, and a
/// row's numbers are counted by 64 bits.
#[verifier::opaque]
pub open spec fn gives_bf16_rows(call: PinnedCall) -> bool {
    let q = call.inputs@[0].spec();
    &&& call.outputs@.len() == 2 && call.outputs@[0].spec() == q && q.element is Bf16
    &&& call.outputs@[1].spec() == call.inputs@[3].spec()
    &&& q.shape.len() == 3 && q.shape[1] * q.shape[2] <= u64::MAX
}

/// **`out` and `left` are what the pinned kernel `call` gave for these operands**: its rows, and
/// the pool as it left it, each in the module's own shape. The operator is `coral/attention` with
/// these words.
#[verifier::opaque]
pub open spec fn stores_and_attends(
    call: PinnedCall,
    words: Seq<nat>,
    x: StoringArrays,
    (out, left): (HloMeaning, HloMeaning),
) -> bool {
    let z = storing_sizes(call);
    &&& call.role is AttendPaged && is_storing(call, z) && words_fit(words, z) && gives_bf16_rows(
        call,
    )
    &&& typed_as(x.queries, rows_of(call)) && typed_as(x.keys, new_rows_of(call)) && typed_as(
        x.values,
        new_rows_of(call),
    ) && typed_as(x.pool, pool_kept(call))
    &&& typed_as(x.pages, call.inputs@[4].spec()) && typed_as(x.lens, call.inputs@[5].spec())
        && typed_as(x.starts, call.inputs@[6].spec())
    &&& out == means::reshape(
        means::called(call.kernel(), handed_to_store(call, x), 0, call.outputs@[0].spec()),
        rows_of(call),
    )
    &&& left == means::reshape(
        means::called(call.kernel(), handed_to_store(call, x), 1, call.outputs@[1].spec()),
        pool_kept(call),
    )
}

/// The shapes that such a kernel takes, each as its list.
pub(crate) proof fn lemma_storing_types(call: PinnedCall)
    requires
        is_storing(call, storing_sizes(call)) && gives_bf16_rows(call),
    ensures
        call.inputs@.len() == 7 && call.outputs@.len() == 2,
        ({
            let (q, k, p) = (
                call.inputs@[0].spec(),
                call.inputs@[1].spec(),
                call.inputs@[3].spec(),
            );
            &&& q.shape == seq![q.shape[0], q.shape[1], q.shape[2]] && q.element is Bf16
            &&& k.shape == seq![q.shape[0], 1, q.shape[2]] && k.element is Bf16
            &&& call.inputs@[2].spec() == k
            &&& p.shape == seq![p.shape[0], p.shape[1], 1, 2, q.shape[2]] && p.element is U16
            &&& call.outputs@[0].spec() == q && call.outputs@[1].spec() == p
            &&& q.shape[1] * q.shape[2] <= u64::MAX && 0 < q.shape[1] && 0 < q.shape[2]
        }),
{
    reveal(is_storing);
    reveal(gives_bf16_rows);
    let z = storing_sizes(call);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    assert(shapes.len() == 7);
    let (q, k, v, p) = (
        call.inputs@[0].spec(),
        call.inputs@[1].spec(),
        call.inputs@[2].spec(),
        call.inputs@[3].spec(),
    );
    assert(shapes[0] == of(q.shape) && shapes[1] == of(k.shape) && shapes[2] == of(v.shape)
        && shapes[3] == of(p.shape));
    assert(of(q.shape).len() == 3 && of(q.shape)[2] == z.dim);
    assert(of(k.shape).len() == 3 && of(k.shape)[0] == z.rows && of(k.shape)[1] == 1 && of(
        k.shape,
    )[2] == z.dim);
    assert(of(v.shape).len() == 3 && of(v.shape)[0] == z.rows && of(v.shape)[1] == 1 && of(
        v.shape,
    )[2] == z.dim);
    assert(of(p.shape).len() == 5 && of(p.shape)[2] == 1 && of(p.shape)[3] == 2 && of(p.shape)[4]
        == z.dim);
    assert(q.shape =~= seq![q.shape[0], q.shape[1], q.shape[2]]);
    assert(k.shape =~= seq![q.shape[0], 1, q.shape[2]]);
    assert(v.shape =~= k.shape);
    assert(p.shape =~= seq![p.shape[0], p.shape[1], 1, 2, q.shape[2]]);
}

/// A call whose types have these shapes and elements is one that stores.
pub(crate) proof fn lemma_is_storing(call: PinnedCall)
    requires
        call.role is AttendPaged,
        call.inputs@.len() == 7 && call.outputs@.len() == 2 && call.constants@.len() == 1,
        ({
            let of = |i: int| call.inputs@[i].spec().shape;
            let (q, k, v, p, l, n, s) = (of(0), of(1), of(2), of(3), of(4), of(5), of(6));
            &&& q.len() == 3 && 0 < q[1] && 0 < q[2]
            &&& k.len() == 3 && k[0] == q[0] && k[1] == 1 && k[2] == q[2] && v == k
            &&& p.len() == 5 && 0 < p[1] && p[2] == 1 && p[3] == 2 && p[4] == q[2]
            &&& l.len() == 2 && n.len() == 1 && n[0] == l[0] && s.len() == 1 && s[0] == l[0] + 1
            &&& call.inputs@[1].spec().element is Bf16 && call.inputs@[2].spec().element is Bf16
            &&& call.inputs@[3].spec().element is U16
            &&& call.outputs@[1].spec() == call.inputs@[3].spec()
            &&& call.constants@[0].0@ == "score_scale_squared"@ && call.constants@[0].1 * q[2]
                == call.constants@[0].2 && 0 < call.constants@[0].2
        }),
    ensures
        is_storing(call, storing_sizes(call)),
{
    reveal(is_storing);
    let z = storing_sizes(call);
    let of = |s: Seq<u64>| s.map_values(|n: u64| n as int);
    let shapes = Seq::new(call.inputs@.len(), |i: int| of(call.inputs@[i].spec().shape));
    assert(shapes[0] =~= seq![z.rows, z.heads, z.dim]);
    assert(shapes[1] =~= seq![z.rows, 1, z.dim]);
    assert(shapes[2] =~= seq![z.rows, 1, z.dim]);
    assert(shapes[3] =~= seq![z.pages, z.page, 1, 2, z.dim]);
    assert(shapes[4] =~= seq![z.requests, z.listed]);
    assert(shapes[5] =~= seq![z.requests]);
    assert(shapes[6] =~= seq![z.requests + 1]);
    assert(shapes =~= seq![
        seq![z.rows, z.heads, z.dim],
        seq![z.rows, 1, z.dim],
        seq![z.rows, 1, z.dim],
        seq![z.pages, z.page, 1, 2, z.dim],
        seq![z.requests, z.listed],
        seq![z.requests],
        seq![z.requests + 1],
    ]);
}

} // verus!
