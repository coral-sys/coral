//! **The sort by name**, exec: a merge sort, so `n` tensors cost about `n log2 n` name comparisons
//! whatever their order (a mixture-of-experts checkpoint lists tens of thousands).
//!
//! Each loop's state is one opaque predicate of [`order`](super::order) advanced by one lemma per
//! step, so every function proves against a small context.
use coral_collections::same::same;
use coral_runtime_plugin::plugin::checkpoint::name_order::check_bytes_before;
use coral_runtime_plugin::plugin::checkpoint::{TensorEntry, GhostTensorEntry};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::order::{
        by_name, lemma_before_total, lemma_by_name_is, lemma_merge_done, lemma_merge_start,
        lemma_merge_take_left, lemma_merge_take_right, lemma_merged, lemma_rev_start,
        lemma_rev_step, lemma_shared_across, lemma_shared_left, lemma_shared_right,
        lemma_by_name_refuses, lemma_sorted_concat, lemma_sorted_short, merging, names_decrease,
        reversing, share_name, sorted_perm,
    },
    coral_runtime_plugin::plugin::checkpoint::{
        entry_views,
        name_order::{bytes_before, names_increase},
    },
};

verus! {

/// Tensor `p` of `va` and tensor `q` of `vb` have one name.
spec fn name_in_both(va: Seq<GhostTensorEntry>, vb: Seq<GhostTensorEntry>, p: int, q: int) -> bool {
    0 <= p < va.len() && 0 <= q < vb.len() && va[p].name == vb[q].name
}

/// **Two name-ordered lists merged into one**: the larger of the two last tensors is moved off at
/// each step, building the result in decreasing name order, which is then reversed. A name in both
/// lists is refused (two tensors share a name). Each step compares the two last names and moves one
/// tensor, and each tensor is moved twice.
#[allow(clippy::len_zero, reason = "Verus specifies Vec len; is_empty has no specification here")]
fn merge_descending(la: Vec<TensorEntry>, lb: Vec<TensorEntry>) -> (r: Result<
    Vec<TensorEntry>,
    Ghost<(int, int)>,
>)
    requires
        names_increase(entry_views(la@)),
        names_increase(entry_views(lb@)),
    ensures
        match r {
            Ok(s) => sorted_perm(entry_views(la@) + entry_views(lb@), entry_views(s@)),
            Err(w) => name_in_both(entry_views(la@), entry_views(lb@), w@.0, w@.1),
        },
{
    let ghost va = entry_views(la@);
    let ghost vb = entry_views(lb@);
    let mut a = la;
    let mut b = lb;
    let mut rev: Vec<TensorEntry> = Vec::new();
    proof {
        lemma_merge_start(va, vb);
        assert(entry_views(rev@) =~= Seq::<GhostTensorEntry>::empty());
        assert(va.take(a@.len() as int) =~= va);
        assert(vb.take(b@.len() as int) =~= vb);
    }
    while a.len() > 0 || b.len() > 0
        invariant
            va == entry_views(la@),
            vb == entry_views(lb@),
            names_increase(va),
            names_increase(vb),
            a@.len() <= va.len(),
            b@.len() <= vb.len(),
            entry_views(a@) == va.take(a@.len() as int),
            entry_views(b@) == vb.take(b@.len() as int),
            merging(va, vb, a@.len() as int, b@.len() as int, entry_views(rev@)),
        decreases a@.len() + b@.len(),
    {
        let ghost na = a@.len() as int;
        let ghost nb = b@.len() as int;
        proof {
            if na > 0 {
                assert(entry_views(a@)[na - 1] == a@[na - 1]@);
                assert(va.take(na)[na - 1] == va[na - 1]);
            }
            if nb > 0 {
                assert(entry_views(b@)[nb - 1] == b@[nb - 1]@);
                assert(vb.take(nb)[nb - 1] == vb[nb - 1]);
            }
        }
        let take_a = if a.len() == 0 {
            false
        } else if b.len() == 0 {
            true
        } else {
            let x = a[a.len() - 1].name.as_slice();
            let y = b[b.len() - 1].name.as_slice();
            if same(x, y) {
                return Err(Ghost((na - 1, nb - 1)));
            }
            let b_first = check_bytes_before(y, x);
            proof {
                if !b_first {
                    lemma_before_total(x@, y@);
                }
            }
            b_first
        };
        move_larger_last(&mut a, &mut b, &mut rev, take_a, Ghost(va), Ghost(vb));
    }
    Ok(reverse_to_ascending(rev, Ghost(va), Ghost(vb)))
}

/// **One merge step**: move the last tensor of `a` (`take_a`) or of `b`, the larger of the two,
/// onto the end of `rev` ([`move_last_of_left`] or [`move_last_of_right`]), keeping the merge
/// state.
fn move_larger_last(
    a: &mut Vec<TensorEntry>,
    b: &mut Vec<TensorEntry>,
    rev: &mut Vec<TensorEntry>,
    take_a: bool,
    va: Ghost<Seq<GhostTensorEntry>>,
    vb: Ghost<Seq<GhostTensorEntry>>,
)
    requires
        names_increase(va@),
        names_increase(vb@),
        old(a)@.len() <= va@.len(),
        old(b)@.len() <= vb@.len(),
        entry_views(old(a)@) == va@.take(old(a)@.len() as int),
        entry_views(old(b)@) == vb@.take(old(b)@.len() as int),
        merging(va@, vb@, old(a)@.len() as int, old(b)@.len() as int, entry_views(old(rev)@)),
        take_a ==> old(a)@.len() > 0 && (old(b)@.len() > 0 ==> bytes_before(
            vb@[old(b)@.len() - 1].name,
            va@[old(a)@.len() - 1].name,
        )),
        !take_a ==> old(b)@.len() > 0 && (old(a)@.len() > 0 ==> bytes_before(
            va@[old(a)@.len() - 1].name,
            vb@[old(b)@.len() - 1].name,
        )),
    ensures
        final(a)@.len() + final(b)@.len() + 1 == old(a)@.len() + old(b)@.len(),
        final(a)@.len() <= va@.len(),
        final(b)@.len() <= vb@.len(),
        entry_views(final(a)@) == va@.take(final(a)@.len() as int),
        entry_views(final(b)@) == vb@.take(final(b)@.len() as int),
        merging(va@, vb@, final(a)@.len() as int, final(b)@.len() as int, entry_views(final(rev)@)),
{
    if take_a {
        move_last_of_left(a, rev, Ghost(b@.len() as int), va, vb);
    } else {
        move_last_of_right(b, rev, Ghost(a@.len() as int), va, vb);
    }
}

/// **One merge step from `a`**: move `a`'s last tensor, the larger of the two last tensors, onto
/// the end of `rev`, keeping the merge state ([`lemma_merge_take_left`]).
fn move_last_of_left(
    a: &mut Vec<TensorEntry>,
    rev: &mut Vec<TensorEntry>,
    nb: Ghost<int>,
    va: Ghost<Seq<GhostTensorEntry>>,
    vb: Ghost<Seq<GhostTensorEntry>>,
)
    requires
        names_increase(va@),
        0 < old(a)@.len() <= va@.len(),
        entry_views(old(a)@) == va@.take(old(a)@.len() as int),
        merging(va@, vb@, old(a)@.len() as int, nb@, entry_views(old(rev)@)),
        nb@ > 0 ==> bytes_before(vb@[nb@ - 1].name, va@[old(a)@.len() - 1].name),
    ensures
        final(a)@.len() + 1 == old(a)@.len(),
        entry_views(final(a)@) == va@.take(final(a)@.len() as int),
        merging(va@, vb@, final(a)@.len() as int, nb@, entry_views(final(rev)@)),
{
    let ghost na = a@.len() as int;
    let ghost r0 = entry_views(rev@);
    proof {
        assert(entry_views(a@)[na - 1] == a@[na - 1]@);
        assert(va@.take(na)[na - 1] == va@[na - 1]);
        lemma_merge_take_left(va@, vb@, na, nb@, r0);
    }
    let t = match a.pop() {
        Some(t) => t,
        None => return,
    };
    proof {
        assert(entry_views(a@) =~= va@.take(na - 1));
    }
    rev.push(t);
    proof {
        assert(entry_views(rev@) =~= r0.push(t@));
    }
}

/// **One merge step from `b`**: as [`move_last_of_left`], with the lists' roles swapped
/// ([`lemma_merge_take_right`]).
fn move_last_of_right(
    b: &mut Vec<TensorEntry>,
    rev: &mut Vec<TensorEntry>,
    na: Ghost<int>,
    va: Ghost<Seq<GhostTensorEntry>>,
    vb: Ghost<Seq<GhostTensorEntry>>,
)
    requires
        names_increase(vb@),
        0 < old(b)@.len() <= vb@.len(),
        entry_views(old(b)@) == vb@.take(old(b)@.len() as int),
        merging(va@, vb@, na@, old(b)@.len() as int, entry_views(old(rev)@)),
        na@ > 0 ==> bytes_before(va@[na@ - 1].name, vb@[old(b)@.len() - 1].name),
    ensures
        final(b)@.len() + 1 == old(b)@.len(),
        entry_views(final(b)@) == vb@.take(final(b)@.len() as int),
        merging(va@, vb@, na@, final(b)@.len() as int, entry_views(final(rev)@)),
{
    let ghost nb = b@.len() as int;
    let ghost r0 = entry_views(rev@);
    proof {
        assert(entry_views(b@)[nb - 1] == b@[nb - 1]@);
        assert(vb@.take(nb)[nb - 1] == vb@[nb - 1]);
        lemma_merge_take_right(va@, vb@, na@, nb, r0);
    }
    let t = match b.pop() {
        Some(t) => t,
        None => return,
    };
    proof {
        assert(entry_views(b@) =~= vb@.take(nb - 1));
    }
    rev.push(t);
    proof {
        assert(entry_views(rev@) =~= r0.push(t@));
    }
}

/// **A finished merge reversed**: `rev` holds both lists' tensors in decreasing name order
/// ([`merge_descending`]'s first loop); moving them off its end one at a time lists them in name
/// order.
#[allow(clippy::len_zero, reason = "Verus specifies Vec len; is_empty has no specification here")]
fn reverse_to_ascending(
    rev: Vec<TensorEntry>,
    va: Ghost<Seq<GhostTensorEntry>>,
    vb: Ghost<Seq<GhostTensorEntry>>,
) -> (out: Vec<TensorEntry>)
    requires
        merging(va@, vb@, 0, 0, entry_views(rev@)),
    ensures
        sorted_perm(va@ + vb@, entry_views(out@)),
{
    let ghost vr = entry_views(rev@);
    let mut rev = rev;
    let mut out: Vec<TensorEntry> = Vec::new();
    proof {
        lemma_merge_done(va@, vb@, vr);
        lemma_rev_start(vr);
        assert(entry_views(out@) =~= Seq::<GhostTensorEntry>::empty());
        assert(vr.take(rev@.len() as int) =~= vr);
    }
    while rev.len() > 0
        invariant
            names_decrease(vr),
            merging(va@, vb@, 0, 0, vr),
            rev@.len() <= vr.len(),
            entry_views(rev@) == vr.take(rev@.len() as int),
            reversing(vr, rev@.len() as int, entry_views(out@)),
        decreases rev@.len(),
    {
        let ghost k = rev@.len() as int;
        proof {
            assert(entry_views(rev@)[k - 1] == rev@[k - 1]@);
            assert(vr.take(k)[k - 1] == vr[k - 1]);
        }
        let ghost o0 = entry_views(out@);
        let t = match rev.pop() {
            Some(t) => t,
            None => return out,
        };
        proof {
            lemma_rev_step(vr, k, o0);
            assert(entry_views(rev@) =~= vr.take(k - 1));
        }
        out.push(t);
        proof {
            assert(entry_views(out@) =~= o0.push(t@));
        }
    }
    proof {
        lemma_merged(va@, vb@, vr, entry_views(out@));
    }
    out
}

/// **The tensors in name order**, or an error that names two tensors with one name. A list of at
/// most one tensor is in order; a longer one is split in half, each half sorted, and the halves
/// merged ([`merge_descending`]).
#[allow(clippy::len_zero, reason = "Verus specifies Vec len; is_empty has no specification here")]
fn merge_sort_by_name(ts: Vec<TensorEntry>) -> (r: Result<Vec<TensorEntry>, Ghost<(int, int)>>)
    ensures
        match r {
            Ok(s) => sorted_perm(entry_views(ts@), entry_views(s@)) && names_increase(
                entry_views(s@),
            ),
            Err(w) => share_name(entry_views(ts@), w@.0, w@.1),
        },
    decreases ts@.len(),
{
    hide(sorted_perm);
    hide(share_name);
    let n = ts.len();
    if n <= 1 {
        proof {
            lemma_sorted_short(entry_views(ts@));
        }
        return Ok(ts);
    }
    let ghost v = entry_views(ts@);
    let mut left = ts;
    let right = left.split_off(n / 2);
    let ghost vl = entry_views(left@);
    let ghost vr = entry_views(right@);
    assert(v =~= vl + vr);
    let l = match merge_sort_by_name(left) {
        Ok(l) => l,
        Err(w) => {
            proof {
                lemma_shared_left(vl, vr, w@);
            }
            return Err(w);
        },
    };
    let r = match merge_sort_by_name(right) {
        Ok(r) => r,
        Err(w) => return Err(Ghost(lemma_shared_right(vl, vr, w@))),
    };
    let ghost sl = entry_views(l@);
    let ghost sr = entry_views(r@);
    match merge_descending(l, r) {
        Ok(m) => {
            proof {
                lemma_sorted_concat(vl, vr, sl, sr, entry_views(m@));
            }
            Ok(m)
        },
        Err(w) => Err(Ghost(lemma_shared_across(vl, vr, sl, sr, w@.0, w@.1))),
    }
}

/// [`by_name`], exec.
pub(super) fn sort_by_name(ts: Vec<TensorEntry>) -> (r: Option<Vec<TensorEntry>>)
    ensures
        match r {
            Some(s) => by_name(entry_views(ts@)) == Some(entry_views(s@)) && sorted_perm(
                entry_views(ts@),
                entry_views(s@),
            ),
            None => by_name(entry_views(ts@)) is None,
        },
{
    let ghost v = entry_views(ts@);
    match merge_sort_by_name(ts) {
        Ok(s) => {
            proof {
                lemma_by_name_is(v, entry_views(s@));
            }
            Some(s)
        },
        Err(w) => {
            proof {
                lemma_by_name_refuses(v, w@.0, w@.1);
            }
            None
        },
    }
}

} // verus!
