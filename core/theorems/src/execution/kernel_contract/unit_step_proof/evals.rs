//! Index terms at a point and at its prefix, and across memories that agree on the words a term
//! reads.
//!
//! - Prefix: an index term that evaluates at `q` evaluates to the same value at any point extending
//!   `q` (it reads no coordinate past `q`, or it would not evaluate at `q`). So an item key
//!   evaluated at `[i]` and a member key at `[i, j]` are the keys at every view point
//!   `(i, j, e, ..)`.
//! - Agreement: a term whose word bytes agree in two memories evaluates the same in both.
//! - Event chain: bytes outside every event's write extent agree at entry and after every event.
use crate::execution::kernel_contract::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// `q` is a prefix of `pt`.
pub open spec fn prefix_of(q: Point, pt: Point) -> bool {
    &&& q.len() <= pt.len()
    &&& forall|k: int| 0 <= k < q.len() ==> #[trigger] q[k] == pt[k]
}

// ---------------------------------------------------------------- prefix
pub proof fn lemma_var_prefix(args: Args, q: Point, pt: Point, v: Var)
    requires
        prefix_of(q, pt),
        var_val(args, q, v) is Some,
    ensures
        var_val(args, pt, v) == var_val(args, q, v),
{
    match v {
        Var::Dim(d) => {
            assert(q[d.0 as int] == pt[d.0 as int]);
        },
        Var::Param(_) => {},
        Var::ItemDiv(_) | Var::ItemMod(_) => {
            assert(q[0] == pt[0]);
        },
    }
}

pub proof fn lemma_sum_terms_prefix(args: Args, q: Point, pt: Point, ts: Seq<(int, Var)>, n: nat)
    requires
        prefix_of(q, pt),
        sum_terms(args, q, ts, n) is Some,
    ensures
        sum_terms(args, pt, ts, n) == sum_terms(args, q, ts, n),
    decreases n,
{
    if n > 0 {
        lemma_sum_terms_prefix(args, q, pt, ts, (n - 1) as nat);
        lemma_var_prefix(args, q, pt, ts[n - 1].1);
    }
}

pub proof fn lemma_sum_strides_prefix(
    args: Args,
    q: Point,
    pt: Point,
    ss: Seq<(DimId, ParamId)>,
    n: nat,
)
    requires
        prefix_of(q, pt),
        sum_strides(args, q, ss, n) is Some,
    ensures
        sum_strides(args, pt, ss, n) == sum_strides(args, q, ss, n),
    decreases n,
{
    if n > 0 {
        lemma_sum_strides_prefix(args, q, pt, ss, (n - 1) as nat);
        lemma_var_prefix(args, q, pt, Var::Dim(ss[n - 1].0));
        lemma_var_prefix(args, q, pt, Var::Param(ss[n - 1].1));
    }
}

/// A term that has a value at a point has it at every point that begins with it.
pub proof fn lemma_linear_prefix(args: Args, q: Point, pt: Point, l: Linear)
    requires
        prefix_of(q, pt),
        eval_linear(args, q, l) is Some,
    ensures
        eval_linear(args, pt, l) == eval_linear(args, q, l),
{
    lemma_sum_terms_prefix(args, q, pt, l.terms, l.terms.len());
    lemma_sum_strides_prefix(args, q, pt, l.stride_terms, l.stride_terms.len());
}

pub proof fn lemma_word_prefix(m: Mem, args: Args, q: Point, pt: Point, w: Word)
    requires
        prefix_of(q, pt),
        word_value(m, args, q, w) is Some,
    ensures
        word_value(m, args, pt, w) == word_value(m, args, q, w),
        word_bytes(args, pt, w) == word_bytes(args, q, w),
{
    lemma_linear_prefix(args, q, pt, w.index);
}

pub proof fn lemma_sum_words_prefix(
    m: Mem,
    args: Args,
    q: Point,
    pt: Point,
    ws: Seq<(int, Word)>,
    n: nat,
)
    requires
        prefix_of(q, pt),
        sum_words(m, args, q, ws, n) is Some,
    ensures
        sum_words(m, args, pt, ws, n) == sum_words(m, args, q, ws, n),
    decreases n,
{
    if n > 0 {
        lemma_sum_words_prefix(m, args, q, pt, ws, (n - 1) as nat);
        lemma_word_prefix(m, args, q, pt, ws[n - 1].1);
    }
}

/// An affine term that evaluates at `q` evaluates to the same value at every point extending `q`.
pub proof fn lemma_affine_prefix(m: Mem, args: Args, q: Point, pt: Point, a: Affine)
    requires
        prefix_of(q, pt),
        eval_affine(m, args, q, a) is Some,
    ensures
        eval_affine(m, args, pt, a) == eval_affine(m, args, q, a),
{
    lemma_linear_prefix(args, q, pt, a.linear);
    lemma_sum_words_prefix(m, args, q, pt, a.words, a.words.len());
}

/// `q` and `pt` both have coordinate `pin_dim()`, and agree there and on `0..lo`.
pub open spec fn same_pinned(q: Point, pt: Point, lo: nat) -> bool {
    &&& q.len() > pin_dim() && pt.len() > pin_dim()
    &&& 1 <= lo <= pin_dim()
    &&& q[pin_dim() as int] == pt[pin_dim() as int]
    &&& forall|k: int| 0 <= k < lo ==> #[trigger] q[k] == pt[k]
}

proof fn lemma_linear_pinned(args: Args, q: Point, pt: Point, l: Linear, lo: nat)
    requires
        same_pinned(q, pt, lo),
        linear_pinned(l, lo),
    ensures
        eval_linear(args, q, l) == eval_linear(args, pt, l),
{
    lemma_terms_pinned(args, q, pt, l, lo, l.terms.len());
    lemma_strides_pinned(args, q, pt, l, lo, l.stride_terms.len());
}

proof fn lemma_terms_pinned(args: Args, q: Point, pt: Point, l: Linear, lo: nat, n: nat)
    requires
        same_pinned(q, pt, lo),
        linear_pinned(l, lo),
        n <= l.terms.len(),
    ensures
        sum_terms(args, q, l.terms, n) == sum_terms(args, pt, l.terms, n),
    decreases n,
{
    if n > 0 {
        lemma_terms_pinned(args, q, pt, l, lo, (n - 1) as nat);
        assert(q[0] == pt[0]);
        assert(var_val(args, q, l.terms[n - 1].1) == var_val(args, pt, l.terms[n - 1].1));
    }
}

proof fn lemma_strides_pinned(args: Args, q: Point, pt: Point, l: Linear, lo: nat, n: nat)
    requires
        same_pinned(q, pt, lo),
        linear_pinned(l, lo),
        n <= l.stride_terms.len(),
    ensures
        sum_strides(args, q, l.stride_terms, n) == sum_strides(args, pt, l.stride_terms, n),
    decreases n,
{
    if n > 0 {
        lemma_strides_pinned(args, q, pt, l, lo, (n - 1) as nat);
        let d = l.stride_terms[n - 1].0;
        assert(var_val(args, q, Var::Dim(d)) == var_val(args, pt, Var::Dim(d)));
    }
}

/// A term that reads only `0..lo` and `pin_dim()` has one value at points that agree there.
pub proof fn lemma_affine_pinned(m: Mem, args: Args, q: Point, pt: Point, a: Affine, lo: nat)
    requires
        same_pinned(q, pt, lo),
        affine_pinned(a, lo),
    ensures
        eval_affine(m, args, q, a) == eval_affine(m, args, pt, a),
{
    lemma_linear_pinned(args, q, pt, a.linear, lo);
    lemma_words_pinned(m, args, q, pt, a, lo, a.words.len());
}

proof fn lemma_words_pinned(m: Mem, args: Args, q: Point, pt: Point, a: Affine, lo: nat, n: nat)
    requires
        same_pinned(q, pt, lo),
        affine_pinned(a, lo),
        n <= a.words.len(),
    ensures
        sum_words(m, args, q, a.words, n) == sum_words(m, args, pt, a.words, n),
    decreases n,
{
    if n > 0 {
        lemma_words_pinned(m, args, q, pt, a, lo, (n - 1) as nat);
        lemma_linear_pinned(args, q, pt, a.words[n - 1].1.index, lo);
    }
}

/// `pt[2]`, the element coordinate.
pub proof fn lemma_elem_affine(m: Mem, args: Args, pt: Point)
    requires
        pt.len() >= 3,
    ensures
        eval_affine(m, args, pt, elem_affine()) == Some(pt[2]),
{
    let a = elem_affine();
    assert(sum_terms(args, pt, a.linear.terms, 0) == Some(0int));
    assert(a.linear.terms[0] == (1int, Var::Dim(DimId(2))));
    assert(var_val(args, pt, a.linear.terms[0].1) == Some(pt[2]));
    assert(1int * pt[2] == pt[2]);
    assert(sum_terms(args, pt, a.linear.terms, 1) == Some(pt[2]));
    assert(sum_strides(args, pt, a.linear.stride_terms, 0) == Some(0int));
    assert(sum_words(m, args, pt, a.words, 0) == Some(0int));
}

// ---------------------------------------------------------------- agreement
pub proof fn lemma_agree_sub(m0: Mem, m1: Mem, s: ISet<Addr>, t: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        t.subset_of(s),
    ensures
        agree_on(m0, m1, t),
{
    assert forall|x: Addr| #[trigger] t.contains(x) implies (m0.bytes.contains_key(x)
        <==> m1.bytes.contains_key(x)) && (m0.bytes.contains_key(x) ==> m0.bytes[x]
        == m1.bytes[x]) by {
        assert(s.contains(x));
    }
}

/// Two memories that each hold on `s` what a third one holds there, hold the same on it.
pub proof fn lemma_agree_trans(m0: Mem, m1: Mem, m2: Mem, s: ISet<Addr>)
    requires
        agree_on(m0, m1, s),
        agree_on(m1, m2, s),
    ensures
        agree_on(m0, m2, s),
{
    assert forall|x: Addr| #[trigger] s.contains(x) implies (m0.bytes.contains_key(x)
        <==> m2.bytes.contains_key(x)) && (m0.bytes.contains_key(x) ==> m0.bytes[x]
        == m2.bytes[x]) by {
        assert(s.contains(x));
    }
}

pub proof fn lemma_read_bytes_agree(m0: Mem, m1: Mem, a: Addr, w: nat)
    requires
        agree_on(m0, m1, byte_range(a, w)),
    ensures
        read_bytes(m0, a, w) == read_bytes(m1, a, w),
{
    assert forall|k: int| 0 <= k < w implies (m0.bytes.contains_key(#[trigger] addr_plus(a, k))
        <==> m1.bytes.contains_key(addr_plus(a, k))) && (m0.bytes.contains_key(addr_plus(a, k))
        ==> m0.bytes[addr_plus(a, k)] == m1.bytes[addr_plus(a, k)]) by {
        assert(byte_range(a, w).contains(addr_plus(a, k)));
    }
    if read_bytes(m0, a, w) is Some {
        assert(read_bytes(m0, a, w).unwrap() =~= read_bytes(m1, a, w).unwrap());
    }
}

pub proof fn lemma_sum_words_agree(
    m0: Mem,
    m1: Mem,
    args: Args,
    pt: Point,
    ws: Seq<(int, Word)>,
    n: nat,
)
    requires
        n <= ws.len(),
        forall|k: int| 0 <= k < n ==> agree_on(m0, m1, #[trigger] word_bytes(args, pt, ws[k].1)),
    ensures
        sum_words(m0, args, pt, ws, n) == sum_words(m1, args, pt, ws, n),
    decreases n,
{
    if n > 0 {
        lemma_sum_words_agree(m0, m1, args, pt, ws, (n - 1) as nat);
        let w = ws[n - 1].1;
        assert(agree_on(m0, m1, word_bytes(args, pt, w)));
        if let Some(a) = word_addr(args, pt, w) {
            lemma_read_bytes_agree(m0, m1, a, word_width(w.kind));
        }
    }
}

/// An affine term evaluates the same in two memories that agree on the words it reads at that
/// point.
pub proof fn lemma_affine_agree(m0: Mem, m1: Mem, args: Args, pt: Point, a: Affine)
    requires
        agree_on(m0, m1, affine_reads(args, pt, a)),
    ensures
        eval_affine(m0, args, pt, a) == eval_affine(m1, args, pt, a),
{
    assert forall|k: int| 0 <= k < a.words.len() implies agree_on(
        m0,
        m1,
        #[trigger] word_bytes(args, pt, a.words[k].1),
    ) by {
        assert forall|x: Addr| #[trigger]
            word_bytes(args, pt, a.words[k].1).contains(x) implies affine_reads(
            args,
            pt,
            a,
        ).contains(x) by {}
        lemma_agree_sub(m0, m1, affine_reads(args, pt, a), word_bytes(args, pt, a.words[k].1));
    }
    lemma_sum_words_agree(m0, m1, args, pt, a.words, a.words.len());
}

// ---------------------------------------------------------------- the event chain
/// The events are physically safe under their integer preconditions, which all hold.
pub open spec fn chain_safe(k: KernelContract, ev: UnitEvent) -> bool {
    &&& event_chain_ok(ev)
    &&& ev.events.len() == k.events.len()
    &&& forall|j: int|
        0 <= j < k.events.len() ==> event_ok(#[trigger] k.events[j], ev.args, ev.events[j])
    &&& all_int_pre(k, ev)
}

/// `s` lies outside every event's write extent.
pub open spec fn outside_writes(k: KernelContract, ev: UnitEvent, s: ISet<Addr>) -> bool {
    forall|j: int|
        0 <= j < k.events.len() ==> s.disjoint(
            views_write_bytes(ev.events[j].m0, ev.args, (#[trigger] k.events[j]).writes),
        )
}

/// Bytes outside every event's write extent are unchanged from entry to the end of event `j`.
pub proof fn lemma_chain_agree(k: KernelContract, ev: UnitEvent, s: ISet<Addr>, j: int)
    requires
        chain_safe(k, ev),
        outside_writes(k, ev, s),
        0 <= j < ev.events.len(),
    ensures
        agree_on(entry(ev), ev.events[j].m1, s),
    decreases j,
{
    let se = ev.events[j];
    assert(ints_hold(k.events[j].int_pre, se.m0, ev.args));
    assert(event_ok(k.events[j], ev.args, se));
    let wb = views_write_bytes(se.m0, ev.args, k.events[j].writes);
    assert(s.disjoint(wb));
    assert forall|x: Addr| #[trigger] s.contains(x) implies se.stores.complement().contains(x) by {
        if se.stores.contains(x) {
            assert(wb.contains(x));
        }
    }
    lemma_agree_sub(se.m0, se.m1, se.stores.complement(), s);
    if j > 0 {
        lemma_chain_agree(k, ev, s, j - 1);
        assert(ev.events[j - 1].m1 == se.m0);
        lemma_agree_trans(entry(ev), se.m0, se.m1, s);
    }
}

/// Bytes outside every event's write extent are unchanged from entry to exit.
pub proof fn lemma_entry_exit_agree(k: KernelContract, ev: UnitEvent, s: ISet<Addr>)
    requires
        chain_safe(k, ev),
        outside_writes(k, ev, s),
    ensures
        agree_on(entry(ev), exit(ev), s),
{
    lemma_chain_agree(k, ev, s, ev.events.len() - 1);
}

} // verus!
