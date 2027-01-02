//! **Places in an array, and their numbers**, the last dimension fastest: the lemmas on those
//! definitions.
#[cfg(verus_keep_ghost)]
use super::products::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{Element, flat, inside, unflat, volume, width};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse};
use vstd::prelude::*;

verus! {

/// An element has 1 to 8 bytes.
pub proof fn lemma_width(e: Element)
    ensures
        1 <= width(e) <= 8,
{
    reveal(width);
}

/// A place is inside where each index is.
pub proof fn lemma_inside(s: Seq<u64>, i: Seq<int>)
    ensures
        inside(s, i) <==> (i.len() == s.len() && forall|d: int|
            0 <= d < i.len() ==> 0 <= #[trigger] i[d] < s[d]),
{
    reveal(inside);
}

/// The last dimension of an array's number of elements.
pub proof fn lemma_volume_last(s: Seq<u64>)
    ensures
        s.len() == 0 ==> volume(s) == 1,
        s.len() > 0 ==> volume(s) == volume(s.drop_last()) * s.last(),
{
    reveal(volume);
}

/// The last dimension of a place's number.
pub proof fn lemma_flat_last(s: Seq<u64>, i: Seq<int>)
    ensures
        s.len() == 0 ==> flat(s, i) == 0,
        s.len() > 0 ==> flat(s, i) == flat(s.drop_last(), i.drop_last()) * s.last() + i.last(),
{
    reveal(flat);
}

/// The last dimension of a number's place.
pub proof fn lemma_unflat_last(s: Seq<u64>, n: int)
    ensures
        s.len() == 0 ==> unflat(s, n) == Seq::<int>::empty(),
        s.len() > 0 ==> unflat(s, n) == unflat(s.drop_last(), n / (s.last() as int)).push(
            n % (s.last() as int),
        ),
{
    reveal(unflat);
}

/// A place has an index for each dimension.
pub proof fn lemma_unflat_len(s: Seq<u64>, n: int)
    ensures
        unflat(s, n).len() == s.len(),
    decreases s.len(),
{
    reveal(unflat);
    if s.len() > 0 {
        lemma_unflat_len(s.drop_last(), n / (s.last() as int));
    }
}

/// The place of nothing but zeros is the first.
pub proof fn lemma_flat_zeros(s: Seq<u64>, i: Seq<int>)
    requires
        i.len() == s.len(),
        forall|d: int| 0 <= d < i.len() ==> #[trigger] i[d] == 0,
    ensures
        flat(s, i) == 0,
    decreases s.len(),
{
    reveal(flat);
    if s.len() > 0 {
        let j = i.drop_last();
        assert forall|d: int| 0 <= d < j.len() implies #[trigger] j[d] == 0 by {
            assert(j[d] == i[d]);
        }
        lemma_flat_zeros(s.drop_last(), j);
        assert(i[i.len() - 1] == 0);
        assert(0 * s.last() == 0);
    }
}

/// **A place has a number below the volume, and the number has that place.**
pub proof fn lemma_flat(s: Seq<u64>, i: Seq<int>)
    requires
        inside(s, i),
    ensures
        0 <= flat(s, i) < volume(s),
        unflat(s, flat(s, i)) == i,
    decreases s.len(),
{
    reveal(flat);
    reveal(unflat);
    reveal(volume);
    reveal(inside);
    if s.len() == 0 {
        assert(i =~= Seq::empty());
    } else {
        let (t, j, m, x) = (s.drop_last(), i.drop_last(), s.last() as int, i.last());
        assert(inside(t, j)) by {
            assert forall|d: int| 0 <= d < j.len() implies 0 <= #[trigger] j[d] < t[d] by {
                assert(j[d] == i[d] && t[d] == s[d]);
            }
        }
        lemma_flat(t, j);
        let (f, v) = (flat(t, j), volume(t));
        assert(0 <= i[i.len() - 1] < s[s.len() - 1]);
        lemma_digit_below(f, v, x, m);
        lemma_turned(f, m);
        lemma_fundamental_div_mod_converse(f * m + x, m, f, x);
        assert(unflat(s, f * m + x) =~= j.push(x));
        assert(j.push(x) =~= i);
    }
}

/// **Each number below the volume has a place, whose number it is.**
pub proof fn lemma_unflat(s: Seq<u64>, n: int)
    requires
        all_some(s),
        0 <= n < volume(s),
    ensures
        inside(s, unflat(s, n)),
        flat(s, unflat(s, n)) == n,
    decreases s.len(),
{
    reveal(flat);
    reveal(unflat);
    reveal(volume);
    reveal(inside);
    if s.len() > 0 {
        let (t, m) = (s.drop_last(), s.last() as int);
        let (q, r, v) = (n / m, n % m, volume(t));
        assert(s[s.len() - 1] > 0);
        lemma_fundamental_div_mod(n, m);
        lemma_digit_below(q, v, r, m);
        assert(all_some(t)) by {
            assert forall|d: int| 0 <= d < t.len() implies 0 < #[trigger] t[d] by {
                assert(t[d] == s[d]);
            }
        }
        lemma_unflat(t, q);
        let (j, i) = (unflat(t, q), unflat(s, n));
        assert(i == j.push(r));
        assert(i.drop_last() =~= j && i.last() == r);
        assert forall|d: int| 0 <= d < i.len() implies 0 <= #[trigger] i[d] < s[d] by {
            if d < j.len() {
                assert(i[d] == j[d] && t[d] == s[d]);
            }
        }
        lemma_turned(q, m);
    }
}

/// An array of which no dimension is empty has elements.
pub proof fn lemma_volume_some(s: Seq<u64>)
    requires
        all_some(s),
    ensures
        0 < volume(s),
    decreases s.len(),
{
    reveal(volume);
    if s.len() > 0 {
        let t = s.drop_last();
        assert(all_some(t)) by {
            assert forall|d: int| 0 <= d < t.len() implies 0 < #[trigger] t[d] by {
                assert(t[d] == s[d]);
            }
        }
        lemma_volume_some(t);
        assert(0 < s[s.len() - 1]);
        lemma_signs(volume(t), s.last() as int);
    }
}

/// **One dimension changes, and the number by its weight.**
pub proof fn lemma_flat_update(s: Seq<u64>, i: Seq<int>, k: int, x: int)
    requires
        i.len() == s.len(),
        0 <= k < s.len(),
    ensures
        flat(s, i.update(k, x)) == flat(s, i) + (x - i[k]) * weight(s, k),
    decreases s.len(),
{
    reveal(flat);
    let (t, j, m, u) = (s.drop_last(), i.drop_last(), s.last() as int, i.update(k, x));
    if k == s.len() - 1 {
        assert(u.drop_last() =~= j);
        assert((x - i[k]) * 1 == x - i[k]);
    } else {
        assert(u.drop_last() =~= j.update(k, x));
        assert(u.last() == i.last() && j[k] == i[k]);
        lemma_flat_update(t, j, k, x);
        let (f, d, w) = (flat(t, j), x - i[k], weight(t, k));
        lemma_times_sum(m, f, d * w);
        lemma_reorder(d, w, m);
    }
}

/// **The first number of a place**: it goes up by one each time the others have been through.
pub proof fn lemma_first(s: Seq<u64>, i: Seq<int>)
    requires
        inside(s, i),
        0 < s.len(),
    ensures
        volume(s) == s[0] * weight(s, 0),
        0 <= flat(s, i) - i[0] * weight(s, 0) < weight(s, 0),
    decreases s.len(),
{
    reveal(flat);
    reveal(volume);
    reveal(inside);
    let (t, j, m, x) = (s.drop_last(), i.drop_last(), s.last() as int, i.last());
    assert(0 <= i[i.len() - 1] < s[s.len() - 1]);
    if s.len() == 1 {
        assert(volume(t) == 1 && flat(t, j) == 0);
        assert(1 * m == m && 0 * m == 0 && s[0] * 1 == s[0] && i[0] * 1 == i[0]);
    } else {
        assert(inside(t, j)) by {
            assert forall|d: int| 0 <= d < j.len() implies 0 <= #[trigger] j[d] < t[d] by {
                assert(j[d] == i[d] && t[d] == s[d]);
            }
        }
        lemma_first(t, j);
        assert(t[0] == s[0] && j[0] == i[0]);
        let (a, e, w, f) = (s[0] as int, i[0], weight(t, 0), flat(t, j));
        lemma_reorder(a, w, m);
        lemma_reorder(e, w, m);
        lemma_digit_below(f - e * w, w, x, m);
        lemma_times_sum(m, f - e * w, e * w);
    }
}

} // verus!
