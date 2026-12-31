//! **Name order**: the tensors of a header listed by name.
//!
//! `by_name` is the one listing of the same tensors with names strictly increasing in byte order;
//! there is none when two tensors share a name. The states of a merge (`merging`) and of a reversal
//! (`reversing`) in progress, with one lemma per step, are what the exec sort walks.
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::{
    name_order::{
        bytes_before, lemma_before_irrefl, lemma_before_trans, lemma_sorted, names_increase,
    },
    GhostTensorEntry,
};

verus! {

/// The names strictly decrease.
pub(super) open spec fn names_decrease(ts: Seq<GhostTensorEntry>) -> bool {
    forall|i: int|
        0 <= i && i + 1 < ts.len() ==> #[trigger] bytes_before(ts[i + 1].name, ts[i].name)
}

/// `s` holds exactly the tensors of `ts`, as many as `ts` has, with names strictly increasing.
pub(super) open spec fn sorted_perm(ts: Seq<GhostTensorEntry>, s: Seq<GhostTensorEntry>) -> bool {
    &&& names_increase(s)
    &&& s.len() == ts.len()
    &&& forall|i: int| 0 <= i < s.len() ==> ts.contains(#[trigger] s[i])
    &&& forall|j: int| 0 <= j < ts.len() ==> s.contains(#[trigger] ts[j])
}

/// `t` inserted at its place in a list in name order; `None` when a tensor of the list has the same
/// name.
pub(super) open spec fn insert(s: Seq<GhostTensorEntry>, t: GhostTensorEntry) -> Option<
    Seq<GhostTensorEntry>,
>
    decreases s.len(),
{
    if s.len() == 0 {
        Some(seq![t])
    } else if bytes_before(s.last().name, t.name) {
        Some(s.push(t))
    } else if s.last().name == t.name {
        None
    } else {
        match insert(s.drop_last(), t) {
            Some(r) => Some(r.push(s.last())),
            None => None,
        }
    }
}

/// **The tensors `ts` in name order**; `None` when two of them share a name.
pub(super) open spec fn by_name(ts: Seq<GhostTensorEntry>) -> Option<Seq<GhostTensorEntry>>
    decreases ts.len(),
{
    if ts.len() == 0 {
        Some(Seq::empty())
    } else {
        match by_name(ts.drop_last()) {
            Some(s) => insert(s, ts.last()),
            None => None,
        }
    }
}

/// Tensors `i` and `j` of `ts` are two tensors with one name.
pub(super) open spec fn share_name(ts: Seq<GhostTensorEntry>, i: int, j: int) -> bool {
    0 <= i < j < ts.len() && ts[i].name == ts[j].name
}

/// **A merge in progress**: the first `na` tensors of `va` and the first `nb` of `vb` are left; `r`
/// holds every other tensor of the two, in decreasing name order, each after both lists' remaining
/// last tensors.
#[verifier::opaque]
pub(super) open spec fn merging(
    va: Seq<GhostTensorEntry>,
    vb: Seq<GhostTensorEntry>,
    na: int,
    nb: int,
    r: Seq<GhostTensorEntry>,
) -> bool {
    &&& 0 <= na <= va.len()
    &&& 0 <= nb <= vb.len()
    &&& na + nb + r.len() == va.len() + vb.len()
    &&& names_decrease(r)
    &&& r.len() > 0 && na > 0 ==> bytes_before(va[na - 1].name, r.last().name)
    &&& r.len() > 0 && nb > 0 ==> bytes_before(vb[nb - 1].name, r.last().name)
    &&& forall|q: int| 0 <= q < r.len() ==> (va + vb).contains(#[trigger] r[q])
    &&& forall|j: int| na <= j < va.len() ==> r.contains(#[trigger] va[j])
    &&& forall|j: int| nb <= j < vb.len() ==> r.contains(#[trigger] vb[j])
}

/// **A reversal in progress**: the first `k` tensors of `vr` are left; `out` holds the others in
/// increasing name order, each before `vr`'s remaining last tensor.
#[verifier::opaque]
pub(super) open spec fn reversing(
    vr: Seq<GhostTensorEntry>,
    k: int,
    out: Seq<GhostTensorEntry>,
) -> bool {
    &&& 0 <= k <= vr.len()
    &&& k + out.len() == vr.len()
    &&& names_increase(out)
    &&& out.len() > 0 && k > 0 ==> bytes_before(out.last().name, vr[k - 1].name)
    &&& forall|q: int| 0 <= q < out.len() ==> vr.contains(#[trigger] out[q])
    &&& forall|j: int| k <= j < vr.len() ==> out.contains(#[trigger] vr[j])
}

/// **Byte order is total**: of two distinct byte strings, one sorts before the other.
pub(super) proof fn lemma_before_total(a: Seq<u8>, b: Seq<u8>)
    requires
        a != b,
    ensures
        bytes_before(a, b) || bytes_before(b, a),
    decreases a.len(),
{
    reveal(bytes_before);
    if a.len() == 0 {
        if b.len() == 0 {
            assert(a =~= b);
        }
    } else if b.len() == 0 {
    } else if a[0] == b[0] {
        let (ra, rb) = (a.subrange(1, a.len() as int), b.subrange(1, b.len() as int));
        assert(ra =~= a.drop_first() && rb =~= b.drop_first());
        if ra == rb {
            assert(a.len() == b.len());
            assert forall|i: int| 0 <= i < a.len() implies a[i] == b[i] by {
                if i > 0 {
                    assert(a[i] == ra[i - 1]);
                    assert(b[i] == rb[i - 1]);
                }
            }
            assert(a =~= b);
        } else {
            lemma_before_total(a.drop_first(), b.drop_first());
        }
    }
}

/// The first tensor of a list in name order sorts before every other.
proof fn lemma_first_least(s: Seq<GhostTensorEntry>, k: int)
    requires
        names_increase(s),
        0 < k < s.len(),
    ensures
        bytes_before(s[0].name, s[k].name),
        s[k] != s[0],
{
    lemma_sorted(s, 0, k);
    lemma_before_irrefl(s[0].name);
}

/// A list in name order without its first tensor is in name order.
proof fn lemma_rest_increases(s: Seq<GhostTensorEntry>)
    requires
        names_increase(s),
        s.len() > 0,
    ensures
        names_increase(s.drop_first()),
{
    reveal(names_increase);
    let r = s.drop_first();
    assert forall|i: int| 0 <= i && i + 1 < r.len() implies #[trigger] bytes_before(
        r[i].name,
        r[i + 1].name,
    ) by {
        assert(r[i] == s[i + 1] && r[i + 1] == s[(i + 1) + 1]);
    }
}

/// **A listing in name order is unique**: two lists in name order holding the same tensors are
/// equal.
pub(super) proof fn lemma_sorted_perm_unique(s: Seq<GhostTensorEntry>, t: Seq<GhostTensorEntry>)
    requires
        names_increase(s),
        names_increase(t),
        forall|i: int| 0 <= i < s.len() ==> t.contains(#[trigger] s[i]),
        forall|j: int| 0 <= j < t.len() ==> s.contains(#[trigger] t[j]),
    ensures
        s == t,
    decreases s.len(),
{
    if s.len() == 0 {
        if t.len() > 0 {
            assert(s.contains(t[0]));
        }
        assert(s =~= t);
    } else if t.len() == 0 {
        assert(t.contains(s[0]));
    } else {
        // The least tensors agree: each sorts before every other tensor of its own list.
        assert(t.contains(s[0]));
        let k = t.index_of(s[0]);
        assert(s.contains(t[0]));
        let m = s.index_of(t[0]);
        if k != 0 && m != 0 {
            lemma_first_least(t, k);
            lemma_first_least(s, m);
            lemma_before_trans(s[0].name, t[0].name, s[0].name);
            lemma_before_irrefl(s[0].name);
        } else if k != 0 {
            assert(t[0] == s[0]);
        }
        assert(s[0] == t[0]);
        let (rs, rt) = (s.drop_first(), t.drop_first());
        lemma_rest_increases(s);
        lemma_rest_increases(t);
        assert forall|i: int| 0 <= i < rs.len() implies rt.contains(#[trigger] rs[i]) by {
            assert(rs[i] == s[i + 1]);
            lemma_first_least(s, i + 1);
            assert(t.contains(s[i + 1]));
            let q = t.index_of(s[i + 1]);
            assert(q != 0);
            assert(rt[q - 1] == t[q]);
        }
        assert forall|j: int| 0 <= j < rt.len() implies rs.contains(#[trigger] rt[j]) by {
            assert(rt[j] == t[j + 1]);
            lemma_first_least(t, j + 1);
            assert(s.contains(t[j + 1]));
            let q = s.index_of(t[j + 1]);
            assert(q != 0);
            assert(rs[q - 1] == s[q]);
        }
        lemma_sorted_perm_unique(rs, rt);
        assert(s =~= seq![s[0]] + rs);
        assert(t =~= seq![t[0]] + rt);
    }
}

/// [`insert`] lists the old tensors and the new one in name order, or finds the old tensor with its
/// name.
proof fn lemma_insert(s: Seq<GhostTensorEntry>, t: GhostTensorEntry) -> (w: int)
    requires
        names_increase(s),
    ensures
        match insert(s, t) {
            Some(r) => sorted_perm(s.push(t), r),
            None => 0 <= w < s.len() && s[w].name == t.name,
        },
    decreases s.len(),
{
    reveal(names_increase);
    let all = s.push(t);
    if s.len() == 0 {
        assert(all =~= seq![t]);
        lemma_sorted_short(all);
        0
    } else if bytes_before(s.last().name, t.name) {
        assert forall|i: int| 0 <= i && i + 1 < all.len() implies #[trigger] bytes_before(
            all[i].name,
            all[i + 1].name,
        ) by {
            if i + 1 < s.len() {
                assert(bytes_before(s[i].name, s[i + 1].name));
            }
        }
        0
    } else if s.last().name == t.name {
        s.len() - 1
    } else {
        let (rest, last) = (s.drop_last(), s.last());
        assert(names_increase(rest)) by {
            assert forall|i: int| 0 <= i && i + 1 < rest.len() implies #[trigger] bytes_before(
                rest[i].name,
                rest[i + 1].name,
            ) by {
                assert(bytes_before(s[i].name, s[i + 1].name));
            }
        }
        let w = lemma_insert(rest, t);
        if let Some(r) = insert(rest, t) {
            lemma_before_total(last.name, t.name);
            lemma_insert_last(s, t, r);
        }
        w
    }
}

/// When `t` sorts before the last tensor of `s`: the other tensors of `s` listed with `t`, then
/// that last tensor, are `s` and `t` in name order.
proof fn lemma_insert_last(s: Seq<GhostTensorEntry>, t: GhostTensorEntry, r: Seq<GhostTensorEntry>)
    requires
        s.len() > 0,
        names_increase(s),
        bytes_before(t.name, s.last().name),
        sorted_perm(s.drop_last().push(t), r),
    ensures
        sorted_perm(s.push(t), r.push(s.last())),
{
    reveal(names_increase);
    let (rest, last, all) = (s.drop_last().push(t), s.last(), s.push(t));
    let out = r.push(last);
    let n = s.len() as int;
    assert forall|i: int| 0 <= i < out.len() implies all.contains(#[trigger] out[i]) by {
        if i < r.len() {
            assert(rest.contains(r[i]));
            let k = rest.index_of(r[i]);
            assert(all[if k < n - 1 {
                k
            } else {
                n
            }] == r[i]);
        } else {
            assert(all[n - 1] == last);
        }
    }
    assert forall|j: int| 0 <= j < all.len() implies out.contains(#[trigger] all[j]) by {
        if j == n - 1 {
            assert(out[r.len() as int] == last);
        } else {
            let k = if j < n {
                j
            } else {
                n - 1
            };
            assert(rest[k] == all[j]);
            assert(r.contains(rest[k]));
            assert(out[r.index_of(rest[k])] == all[j]);
        }
    }
    assert forall|i: int| 0 <= i && i + 1 < out.len() implies #[trigger] bytes_before(
        out[i].name,
        out[i + 1].name,
    ) by {
        if i + 1 < r.len() {
            assert(bytes_before(r[i].name, r[i + 1].name));
        } else {
            assert(rest.contains(r[i]));
            let k = rest.index_of(r[i]);
            if k < n - 1 {
                lemma_sorted(s, k, n - 1);
            }
        }
    }
}

/// Listing all tensors of `ts` but the last in name order, then inserting the last at its place,
/// lists `ts` in name order.
proof fn lemma_by_name_step(
    ts: Seq<GhostTensorEntry>,
    s: Seq<GhostTensorEntry>,
    r: Seq<GhostTensorEntry>,
)
    requires
        ts.len() > 0,
        sorted_perm(ts.drop_last(), s),
        sorted_perm(s.push(ts.last()), r),
    ensures
        sorted_perm(ts, r),
{
    let (rest, last) = (ts.drop_last(), ts.last());
    assert forall|i: int| 0 <= i < r.len() implies ts.contains(#[trigger] r[i]) by {
        assert(s.push(last).contains(r[i]));
        let k = s.push(last).index_of(r[i]);
        if k < s.len() {
            assert(rest.contains(s[k]));
            assert(ts[rest.index_of(s[k])] == r[i]);
        } else {
            assert(ts[ts.len() - 1] == r[i]);
        }
    }
    assert forall|j: int| 0 <= j < ts.len() implies r.contains(#[trigger] ts[j]) by {
        if j < rest.len() {
            assert(s.contains(rest[j]));
            assert(s.push(last)[s.index_of(rest[j])] == ts[j]);
        } else {
            assert(s.push(last)[s.len() as int] == ts[j]);
        }
        assert(s.push(last).contains(ts[j]));
        let k = s.push(last).index_of(ts[j]);
        assert(r.contains(s.push(last)[k]));
    }
}

/// [`by_name`] lists the same tensors in name order, or two of them share a name.
proof fn lemma_by_name(ts: Seq<GhostTensorEntry>) -> (w: (int, int))
    ensures
        match by_name(ts) {
            Some(s) => sorted_perm(ts, s),
            None => share_name(ts, w.0, w.1),
        },
    decreases ts.len(),
{
    reveal(names_increase);
    if ts.len() == 0 {
        assert(ts =~= Seq::empty());
        return (0, 0);
    }
    let (rest, last) = (ts.drop_last(), ts.last());
    let w = lemma_by_name(rest);
    if let Some(s) = by_name(rest) {
        let p = lemma_insert(s, last);
        if let Some(r) = insert(s, last) {
            lemma_by_name_step(ts, s, r);
            w
        } else {
            assert(rest.contains(s[p]));
            (rest.index_of(s[p]), ts.len() - 1)
        }
    } else {
        w
    }
}

/// **A listing in name order is [`by_name`].**
pub(super) proof fn lemma_by_name_is(ts: Seq<GhostTensorEntry>, s: Seq<GhostTensorEntry>)
    requires
        sorted_perm(ts, s),
    ensures
        by_name(ts) == Some(s),
{
    let w = lemma_by_name(ts);
    if let Some(c) = by_name(ts) {
        assert forall|i: int| 0 <= i < c.len() implies s.contains(#[trigger] c[i]) by {
            assert(ts.contains(c[i]));
            assert(s.contains(ts[ts.index_of(c[i])]));
        }
        assert forall|i: int| 0 <= i < s.len() implies c.contains(#[trigger] s[i]) by {
            assert(ts.contains(s[i]));
            assert(c.contains(ts[ts.index_of(s[i])]));
        }
        lemma_sorted_perm_unique(c, s);
    } else {
        lemma_shared_name(ts, s, w.0, w.1);
    }
}

/// **A list in which two tensors share a name has no [`by_name`].**
pub(super) proof fn lemma_by_name_refuses(ts: Seq<GhostTensorEntry>, i: int, j: int)
    requires
        share_name(ts, i, j),
    ensures
        by_name(ts) is None,
{
    let _w = lemma_by_name(ts);
    if let Some(s) = by_name(ts) {
        lemma_shared_name(ts, s, i, j);
    }
}

/// A list in which two tensors share a name has no listing in name order.
proof fn lemma_shared_name(ts: Seq<GhostTensorEntry>, s: Seq<GhostTensorEntry>, i: int, j: int)
    requires
        share_name(ts, i, j),
        sorted_perm(ts, s),
    ensures
        false,
{
    assert(s.contains(ts[i]) && s.contains(ts[j]));
    let (p, q) = (s.index_of(ts[i]), s.index_of(ts[j]));
    lemma_distinct(s);
    assert(p == q);
    // `s` has no repeat and the same tensors, as many as `ts`: `ts` has no repeat either.
    assert(s.no_duplicates());
    s.unique_seq_to_set();
    assert forall|t: GhostTensorEntry| ts.contains(t) == s.contains(t) by {
        if ts.contains(t) {
            assert(s.contains(ts[ts.index_of(t)]));
        }
        if s.contains(t) {
            assert(ts.contains(s[s.index_of(t)]));
        }
    }
    assert(ts.to_set() =~= s.to_set());
    ts.lemma_no_dup_set_cardinality();
    assert(ts[i] != ts[j]);
}

/// Names that strictly increase are distinct.
pub(super) proof fn lemma_distinct(s: Seq<GhostTensorEntry>)
    requires
        names_increase(s),
    ensures
        forall|i: int, j: int|
            0 <= i < j < s.len() ==> (#[trigger] s[i]).name != (#[trigger] s[j]).name,
{
    assert forall|i: int, j: int| 0 <= i < j < s.len() implies (#[trigger] s[i]).name != (
    #[trigger] s[j]).name by {
        lemma_sorted(s, i, j);
        lemma_before_irrefl(s[i].name);
    }
}

/// Two tensors that share a name in the right half share it in the whole.
pub(super) proof fn lemma_shared_right(
    vl: Seq<GhostTensorEntry>,
    vr: Seq<GhostTensorEntry>,
    w: (int, int),
) -> (r: (int, int))
    requires
        share_name(vr, w.0, w.1),
    ensures
        share_name(vl + vr, r.0, r.1),
{
    let r = (vl.len() + w.0, vl.len() + w.1);
    assert((vl + vr)[r.0] == vr[w.0] && (vl + vr)[r.1] == vr[w.1]);
    r
}

/// Two tensors that share a name in the left half share it in the whole.
pub(super) proof fn lemma_shared_left(
    vl: Seq<GhostTensorEntry>,
    vr: Seq<GhostTensorEntry>,
    w: (int, int),
)
    requires
        share_name(vl, w.0, w.1),
    ensures
        share_name(vl + vr, w.0, w.1),
{
    assert((vl + vr)[w.0] == vl[w.0] && (vl + vr)[w.1] == vl[w.1]);
}

/// A name in the listings of both halves is the name of two tensors of the whole.
pub(super) proof fn lemma_shared_across(
    vl: Seq<GhostTensorEntry>,
    vr: Seq<GhostTensorEntry>,
    sl: Seq<GhostTensorEntry>,
    sr: Seq<GhostTensorEntry>,
    p: int,
    q: int,
) -> (r: (int, int))
    requires
        sorted_perm(vl, sl),
        sorted_perm(vr, sr),
        0 <= p < sl.len(),
        0 <= q < sr.len(),
        sl[p].name == sr[q].name,
    ensures
        share_name(vl + vr, r.0, r.1),
{
    assert(vl.contains(sl[p]) && vr.contains(sr[q]));
    let i = vl.index_of(sl[p]);
    let j = vr.index_of(sr[q]);
    assert((vl + vr)[i] == vl[i] && (vl + vr)[vl.len() + j] == vr[j]);
    (i, vl.len() + j)
}

/// The start of a merge: no tensor has moved.
pub(super) proof fn lemma_merge_start(va: Seq<GhostTensorEntry>, vb: Seq<GhostTensorEntry>)
    ensures
        merging(va, vb, va.len() as int, vb.len() as int, Seq::empty()),
{
    reveal(merging);
}

/// Appending a tensor that sorts before the last one keeps a list in decreasing name order.
pub(super) proof fn lemma_desc_push(r: Seq<GhostTensorEntry>, t: GhostTensorEntry)
    requires
        names_decrease(r),
        r.len() > 0 ==> bytes_before(t.name, r.last().name),
    ensures
        names_decrease(r.push(t)),
{
    let w = r.push(t);
    assert forall|i: int| 0 <= i && i + 1 < w.len() implies #[trigger] bytes_before(
        w[i + 1].name,
        w[i].name,
    ) by {
        if i + 1 < r.len() {
            assert(w[i] == r[i] && w[i + 1] == r[i + 1]);
        } else {
            assert(w[i] == r.last() && w[i + 1] == t);
        }
    }
}

/// Appending a tensor of `all` keeps every tensor of the list in `all`.
pub(super) proof fn lemma_from_push(
    all: Seq<GhostTensorEntry>,
    r: Seq<GhostTensorEntry>,
    t: GhostTensorEntry,
)
    requires
        forall|q: int| 0 <= q < r.len() ==> all.contains(#[trigger] r[q]),
        all.contains(t),
    ensures
        forall|q: int| 0 <= q < r.push(t).len() ==> all.contains(#[trigger] r.push(t)[q]),
{
    let w = r.push(t);
    assert forall|q: int| 0 <= q < w.len() implies all.contains(#[trigger] w[q]) by {
        if q < r.len() {
            assert(w[q] == r[q]);
        }
    }
}

/// The list holds `v[m + 1..]`, or `v[m..]` when `taken` is false; appending `v[m]` when `taken`
/// (any `t` otherwise) makes it hold `v[m..]`.
pub(super) proof fn lemma_held_push(
    v: Seq<GhostTensorEntry>,
    m: int,
    r: Seq<GhostTensorEntry>,
    t: GhostTensorEntry,
    taken: bool,
)
    requires
        0 <= m < v.len() || (!taken && m == v.len()),
        taken ==> t == v[m] && forall|j: int| m < j < v.len() ==> r.contains(#[trigger] v[j]),
        !taken ==> forall|j: int| m <= j < v.len() ==> r.contains(#[trigger] v[j]),
    ensures
        forall|j: int| m <= j < v.len() ==> r.push(t).contains(#[trigger] v[j]),
{
    let w = r.push(t);
    assert forall|j: int| m <= j < v.len() implies w.contains(#[trigger] v[j]) by {
        if taken && j == m {
            assert(w[w.len() - 1] == v[j]);
        } else {
            let q = r.index_of(v[j]);
            assert(w[q] == v[j]);
        }
    }
}

/// Moving off `va`'s last tensor, when it is the larger of the two last tensors, keeps the merge
/// state: order ([`lemma_desc_push`]), every tensor from the two lists ([`lemma_from_push`]), every
/// moved tensor held ([`lemma_held_push`], once per list).
pub(super) proof fn lemma_merge_take_left(
    va: Seq<GhostTensorEntry>,
    vb: Seq<GhostTensorEntry>,
    na: int,
    nb: int,
    r: Seq<GhostTensorEntry>,
)
    requires
        merging(va, vb, na, nb, r),
        names_increase(va),
        na > 0,
        nb > 0 ==> bytes_before(vb[nb - 1].name, va[na - 1].name),
    ensures
        merging(va, vb, na - 1, nb, r.push(va[na - 1])),
{
    reveal(names_increase);
    reveal(merging);
    let t = va[na - 1];
    assert(r.push(t).last() == t);
    assert((va + vb)[na - 1] == t);
    if na > 1 {
        assert(bytes_before(va[na - 2].name, va[(na - 2) + 1].name));
    }
    lemma_held_push(va, na - 1, r, t, true);
    lemma_held_push(vb, nb, r, t, false);
    lemma_desc_push(r, t);
    lemma_from_push(va + vb, r, t);
}

/// Moving off `vb`'s last tensor, when it is the larger of the two last tensors, keeps the merge
/// state (as [`lemma_merge_take_left`], with the lists' roles swapped).
pub(super) proof fn lemma_merge_take_right(
    va: Seq<GhostTensorEntry>,
    vb: Seq<GhostTensorEntry>,
    na: int,
    nb: int,
    r: Seq<GhostTensorEntry>,
)
    requires
        merging(va, vb, na, nb, r),
        names_increase(vb),
        nb > 0,
        na > 0 ==> bytes_before(va[na - 1].name, vb[nb - 1].name),
    ensures
        merging(va, vb, na, nb - 1, r.push(vb[nb - 1])),
{
    reveal(names_increase);
    reveal(merging);
    let t = vb[nb - 1];
    assert(r.push(t).last() == t);
    assert((va + vb)[va.len() + nb - 1] == t);
    if nb > 1 {
        assert(bytes_before(vb[nb - 2].name, vb[(nb - 2) + 1].name));
    }
    lemma_held_push(va, na, r, t, false);
    lemma_held_push(vb, nb - 1, r, t, true);
    lemma_desc_push(r, t);
    lemma_from_push(va + vb, r, t);
}

/// A finished merge holds every tensor of both lists, in decreasing name order.
pub(super) proof fn lemma_merge_done(
    va: Seq<GhostTensorEntry>,
    vb: Seq<GhostTensorEntry>,
    r: Seq<GhostTensorEntry>,
)
    requires
        merging(va, vb, 0, 0, r),
    ensures
        names_decrease(r),
        r.len() == va.len() + vb.len(),
{
    reveal(merging);
}

/// The start of a reversal: no tensor has moved.
pub(super) proof fn lemma_rev_start(vr: Seq<GhostTensorEntry>)
    ensures
        reversing(vr, vr.len() as int, Seq::empty()),
{
    reveal(names_increase);
    reveal(reversing);
}

/// Moving `vr`'s last remaining tensor to the end of `out` keeps the reversal state.
pub(super) proof fn lemma_rev_step(vr: Seq<GhostTensorEntry>, k: int, out: Seq<GhostTensorEntry>)
    requires
        reversing(vr, k, out),
        names_decrease(vr),
        k > 0,
    ensures
        reversing(vr, k - 1, out.push(vr[k - 1])),
{
    reveal(names_increase);
    reveal(reversing);
    let t = vr[k - 1];
    let w = out.push(t);
    if k > 1 {
        assert(bytes_before(vr[(k - 2) + 1].name, vr[k - 2].name));
    }
    assert forall|i: int| 0 <= i && i + 1 < w.len() implies #[trigger] bytes_before(
        w[i].name,
        w[i + 1].name,
    ) by {
        if i + 1 < out.len() {
            assert(w[i] == out[i] && w[i + 1] == out[i + 1]);
        } else {
            assert(w[i] == out.last() && w[i + 1] == t);
        }
    }
    assert forall|q: int| 0 <= q < w.len() implies vr.contains(#[trigger] w[q]) by {
        if q < out.len() {
            assert(w[q] == out[q]);
        } else {
            assert(vr[k - 1] == w[q]);
        }
    }
    assert forall|j: int| k - 1 <= j < vr.len() implies w.contains(#[trigger] vr[j]) by {
        if j == k - 1 {
            assert(w[w.len() - 1] == vr[j]);
        } else {
            let q = out.index_of(vr[j]);
            assert(w[q] == vr[j]);
        }
    }
}

/// The merged tensors, reversed, are the two lists' tensors in name order.
pub(super) proof fn lemma_merged(
    va: Seq<GhostTensorEntry>,
    vb: Seq<GhostTensorEntry>,
    vr: Seq<GhostTensorEntry>,
    out: Seq<GhostTensorEntry>,
)
    requires
        merging(va, vb, 0, 0, vr),
        reversing(vr, 0, out),
    ensures
        sorted_perm(va + vb, out),
{
    reveal(merging);
    reveal(reversing);
    let all = va + vb;
    assert forall|i: int| 0 <= i < out.len() implies all.contains(#[trigger] out[i]) by {
        let q = vr.index_of(out[i]);
        assert(all.contains(vr[q]));
    }
    assert forall|j: int| 0 <= j < all.len() implies out.contains(#[trigger] all[j]) by {
        if j < va.len() {
            assert(all[j] == va[j]);
            assert(vr.contains(va[j]));
        } else {
            assert(all[j] == vb[j - va.len()]);
            assert(vr.contains(vb[j - va.len()]));
        }
        let q = vr.index_of(all[j]);
        assert(out.contains(vr[q]));
    }
}

/// A list of at most one tensor is its own name-ordered listing.
pub(super) proof fn lemma_sorted_short(v: Seq<GhostTensorEntry>)
    requires
        v.len() <= 1,
    ensures
        sorted_perm(v, v),
        names_increase(v),
{
    reveal(names_increase);
    if v.len() == 1 {
        assert(v.contains(v[0]));
    }
}

/// Listing two halves in name order and then merging the listings lists the whole in name order.
pub(super) proof fn lemma_sorted_concat(
    vl: Seq<GhostTensorEntry>,
    vr: Seq<GhostTensorEntry>,
    sl: Seq<GhostTensorEntry>,
    sr: Seq<GhostTensorEntry>,
    sm: Seq<GhostTensorEntry>,
)
    requires
        sorted_perm(vl, sl),
        sorted_perm(vr, sr),
        sorted_perm(sl + sr, sm),
    ensures
        sorted_perm(vl + vr, sm),
        names_increase(sm),
{
    let v = vl + vr;
    let c = sl + sr;
    assert forall|i: int| 0 <= i < sm.len() implies v.contains(#[trigger] sm[i]) by {
        let q = c.index_of(sm[i]);
        if q < sl.len() {
            assert(c[q] == sl[q] && vl.contains(sl[q]));
            let p = vl.index_of(sl[q]);
            assert(v[p] == vl[p]);
        } else {
            assert(c[q] == sr[q - sl.len()] && vr.contains(sr[q - sl.len()]));
            let p = vr.index_of(sr[q - sl.len()]);
            assert(v[vl.len() + p] == vr[p]);
        }
    }
    assert forall|j: int| 0 <= j < v.len() implies sm.contains(#[trigger] v[j]) by {
        if j < vl.len() {
            assert(v[j] == vl[j] && sl.contains(vl[j]));
            let p = sl.index_of(vl[j]);
            assert(c[p] == sl[p] && sm.contains(c[p]));
        } else {
            assert(v[j] == vr[j - vl.len()] && sr.contains(vr[j - vl.len()]));
            let p = sr.index_of(vr[j - vl.len()]);
            assert(c[sl.len() + p] == sr[p] && sm.contains(c[sl.len() + p]));
        }
    }
}

} // verus!
