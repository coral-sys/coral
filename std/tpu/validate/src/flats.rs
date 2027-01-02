//! **Flat places**: where an element stands when an array is read in a row, as a linear map; and
//! the way back, a place from its number in the row, where that is linear too.
use crate::linear::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::sums::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::flat;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{inside, unflat, volume};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// A place has a number below the volume, and the number has that place.
pub(crate) proof fn lemma_flat(s: Seq<u64>, i: Seq<int>)
    requires
        inside(s, i),
    ensures
        0 <= flat(s, i) < volume(s) && unflat(s, flat(s, i)) == i,
    decreases s.len(),
{
    reveal(flat);
    reveal(unflat);
    reveal(volume);
    lemma_inside(s, i);
    if s.len() == 0 {
        assert(i =~= Seq::empty());
    } else {
        let (t, j, m, x) = (s.drop_last(), i.drop_last(), s.last() as int, i.last());
        lemma_inside(t, j);
        assert forall|d: int| 0 <= d < j.len() implies 0 <= #[trigger] j[d] < t[d] by {
            assert(j[d] == i[d] && t[d] == s[d]);
        }
        lemma_flat(t, j);
        let (f, v) = (flat(t, j), volume(t));
        assert(0 <= i[i.len() - 1] < s[s.len() - 1]);
        assert(0 <= f * m + x < v * m) by {
            lemma_mul_nonnegative(f, m);
            lemma_mul_inequality(f, v - 1, m);
            lemma_mul_is_distributive_sub_other_way(m, v, 1);
        }
        lemma_mul_is_commutative(f, m);
        lemma_fundamental_div_mod_converse(f * m + x, m, f, x);
        assert(j.push(x) =~= i);
    }
}

/// The map counts in the row by the first `d` dimensions.
#[verifier::opaque]
spec fn counts_to(l: PointMap, shape: Seq<u64>, d: int) -> bool {
    forall|q: Seq<int>|
        q.len() == shape.len() + 1 ==> #[trigger] lin(l, q) == flat(
            shape.take(d),
            q.skip(1).take(d),
        )
}

proof fn lemma_first_flat(l: PointMap, shape: Seq<u64>)
    requires
        forall|q: Seq<int>| #[trigger] lin(l, q) == 0,
    ensures
        counts_to(l, shape, 0),
{
    reveal(counts_to);
    reveal(flat);
}

proof fn lemma_next_flat(shape: Seq<u64>, (all, next): (PointMap, PointMap), d: int)
    requires
        0 <= d < shape.len() && counts_to(all, shape, d),
        forall|q: Seq<int>| #[trigger] lin(next, q) == q[d + 1] + shape[d] * lin(all, q),
    ensures
        counts_to(next, shape, d + 1),
{
    reveal(flat);
    reveal(counts_to);
    assert forall|q: Seq<int>| q.len() == shape.len() + 1 implies #[trigger] lin(next, q) == flat(
        shape.take(d + 1),
        q.skip(1).take(d + 1),
    ) by {
        let (s, i) = (shape.take(d + 1), q.skip(1).take(d + 1));
        assert(s.drop_last() =~= shape.take(d) && i.drop_last() =~= q.skip(1).take(d));
        lemma_mul_is_commutative(shape[d] as int, lin(all, q));
    }
}

proof fn lemma_last_flat(l: PointMap, shape: Seq<u64>)
    requires
        counts_to(l, shape, shape.len() as int),
    ensures
        forall|q: Seq<int>|
            q.len() == shape.len() + 1 ==> #[trigger] lin(l, q) == flat(shape, q.skip(1)),
{
    reveal(counts_to);
    assert forall|q: Seq<int>| q.len() == shape.len() + 1 implies #[trigger] lin(l, q) == flat(
        shape,
        q.skip(1),
    ) by {
        assert(shape.take(shape.len() as int) =~= shape);
        assert(q.skip(1).take(shape.len() as int) =~= q.skip(1));
    }
}

/// The number in the row, by the chip and the place.
pub(crate) fn flat_form(shape: &Vec<u64>) -> (r: Option<PointMap>)
    requires
        shape@.len() < 1000,
    ensures
        r matches Some(l) ==> l.ks@.len() == shape@.len() + 1 && forall|q: Seq<int>|
            q.len() == shape@.len() + 1 ==> #[trigger] lin(l, q) == flat(shape@, q.skip(1)),
{
    let w = shape.len() + 1;
    let mut all = constant(0, w);
    let mut d: usize = 0;
    proof {
        lemma_first_flat(all, shape@);
    }
    while d < shape.len()
        invariant
            d <= shape@.len() < 1000 && w == shape@.len() + 1 && all.ks@.len() == w,
            counts_to(all, shape@, d as int),
        decreases shape@.len() - d,
    {
        if shape[d] > 0x7fff_ffff {
            return None;
        }
        let next = add_scaled(&number(d + 1, 0, w), shape[d] as i64, &all)?;
        proof {
            lemma_next_flat(shape@, (all, next), d as int);
        }
        all = next;
        d += 1;
    }
    proof {
        lemma_last_flat(all, shape@);
    }
    Some(all)
}

/// Each factor as a quotient and a rest. No proof rests on it: what it gives is checked.
fn divided(f: &PointMap, n: u64) -> (r: Option<(PointMap, PointMap)>)
    ensures
        r matches Some((q, x)) ==> q.ks@.len() == f.ks@.len() && x.ks@.len() == f.ks@.len(),
{
    if n == 0 || n > 0x7fff_ffff {
        return None;
    }
    let (mut qs, mut xs): (Vec<i64>, Vec<i64>) = (Vec::new(), Vec::new());
    let mut d: usize = 0;
    while d < f.ks.len()
        invariant
            d <= f.ks@.len() && qs@.len() == d && xs@.len() == d && 0 < n <= 0x7fff_ffff,
        decreases f.ks@.len() - d,
    {
        let (q, x) = cut(f.ks[d], n)?;
        qs.push(q);
        xs.push(x);
        d += 1;
    }
    let (q, x) = cut(f.base, n)?;
    Some((PointMap { base: q, ks: qs }, PointMap { base: x, ks: xs }))
}

/// Quotient and rest. Promises nothing: its caller does not lean on it.
fn cut(k: i64, n: u64) -> Option<(i64, i64)>
    requires
        0 < n <= 0x7fff_ffff,
{
    if k < 0 {
        return None;
    }
    let (q, x) = (k as u64 / n, k as u64 % n);
    proof {
        lemma_div_nonincreasing(k as int, n as int);
    }
    Some((q as i64, x as i64))
}

/// Everywhere in the box the map names the place whose number in the row is `f`.
#[verifier::opaque]
pub(crate) open(crate) spec fn at_flat(
    shape: Seq<u64>,
    sizes: Seq<u64>,
    f: PointMap,
    m: Seq<PointMap>,
) -> bool {
    forall|p: Seq<int>| #[trigger]
        boxed(sizes, p) ==> inside(shape, place(m, p).skip(1)) && flat(shape, place(m, p).skip(1))
            == lin(f, p)
}

proof fn lemma_at_flat(
    (shape, sizes): (Seq<u64>, Seq<u64>),
    (l, f): (PointMap, PointMap),
    m: Seq<PointMap>,
)
    requires
        m.len() == shape.len() + 1,
        forall|q: Seq<int>|
            q.len() == shape.len() + 1 ==> #[trigger] lin(l, q) == flat(shape, q.skip(1)),
        forall|p: Seq<int>| lin(l, #[trigger] place(m, p)) == lin(f, p),
        forall|e: int, p: Seq<int>|
            0 <= e < shape.len() && #[trigger] boxed(sizes, p) ==> 0 <= #[trigger] lin(m[e + 1], p)
                < shape[e],
    ensures
        at_flat(shape, sizes, f, m),
{
    reveal(at_flat);
    assert forall|p: Seq<int>| #[trigger] boxed(sizes, p) implies inside(shape, place(m, p).skip(1))
        && flat(shape, place(m, p).skip(1)) == lin(f, p) by {
        let j = place(m, p).skip(1);
        lemma_inside(shape, j);
        assert forall|d: int| 0 <= d < j.len() implies 0 <= #[trigger] j[d] < shape[d] by {
            assert(j[d] == lin(m[d + 1], p));
        }
        assert(lin(l, place(m, p)) == flat(shape, j));
    }
}

/// The same, where the number in the row is found by the map `back` of the place.
proof fn lemma_found(
    (shape, sizes): (Seq<u64>, Seq<u64>),
    (l, back, f): (PointMap, PointMap, PointMap),
    m: Seq<PointMap>,
)
    requires
        m.len() == shape.len() + 1,
        forall|q: Seq<int>|
            q.len() == shape.len() + 1 ==> #[trigger] lin(l, q) == flat(shape, q.skip(1)),
        forall|p: Seq<int>| #[trigger] lin(back, p) == lin(l, place(m, p)),
        forall|p: Seq<int>| #[trigger] lin(back, p) == lin(f, p),
        forall|e: int, p: Seq<int>|
            0 <= e < shape.len() && #[trigger] boxed(sizes, p) ==> 0 <= #[trigger] lin(m[e + 1], p)
                < shape[e],
    ensures
        at_flat(shape, sizes, f, m),
{
    assert forall|p: Seq<int>| lin(l, #[trigger] place(m, p)) == lin(f, p) by {
        assert(lin(back, p) == lin(f, p));
    }
    lemma_at_flat((shape, sizes), (l, f), m);
}

/// The place, each number by itself: the rest by the last length, then by the one before.
fn digits(shape: &Vec<u64>, f: &PointMap, chip: PointMap) -> (r: Option<Vec<PointMap>>)
    requires
        chip.ks@.len() == f.ks@.len(),
    ensures
        r matches Some(m) ==> wide(m@, f.ks@.len() as int) && m@.len() > 0 && m@[0] == chip,
{
    let w = f.ks.len();
    let mut rest = add_scaled(&constant(0, w), 1, f)?;
    let mut back: Vec<PointMap> = Vec::new();
    let mut d = shape.len();
    while d > 1
        invariant
            d <= shape@.len() && w == f.ks@.len() && rest.ks@.len() == w && wide(back@, w as int),
        decreases d,
    {
        let (q, x) = divided(&rest, shape[d - 1])?;
        back.push(x);
        rest = q;
        d -= 1;
    }
    if d == 1 {
        back.push(rest);
    }
    let mut m: Vec<PointMap> = Vec::new();
    m.push(chip);
    while let Some(l) = back.pop()
        invariant
            wide(back@, w as int) && wide(m@, w as int) && m@.len() > 0 && m@[0] == chip,
        decreases back@.len(),
    {
        m.push(l);
    }
    Some(m)
}

/// **The place whose number in the row is `f`**, on the chip that `chip` names, if it is linear in
/// the whole box.
pub(crate) fn unflattened(shape: &Vec<u64>, sizes: &Vec<u64>, f: &PointMap, chip: PointMap) -> (r:
    Option<Vec<PointMap>>)
    requires
        f.ks@.len() == sizes@.len() && chip.ks@.len() == sizes@.len(),
    ensures
        r matches Some(m) ==> m@.len() == shape@.len() + 1 && wide(m@, sizes@.len() as int) && m@[0]
            == chip && at_flat(shape@, sizes@, *f, m@),
{
    if shape.len() >= 1000 {
        return None;
    }
    let m = digits(shape, f, chip)?;
    if m.len() != shape.len() + 1 {
        return None;
    }
    let l = flat_form(shape)?;
    let back = behind(&l, &m, sizes.len())?;
    if !alike(&back, f) {
        return None;
    }
    let mut d: usize = 0;
    while d < shape.len()
        invariant
            d <= shape@.len() && m@.len() == shape@.len() + 1 && wide(m@, sizes@.len() as int),
            forall|e: int, p: Seq<int>|
                0 <= e < d && #[trigger] boxed(sizes@, p) ==> 0 <= #[trigger] lin(m@[e + 1], p)
                    < shape@[e],
        decreases shape@.len() - d,
    {
        assert(m@[d + 1].ks@.len() == sizes@.len());
        if !stays(&m[d + 1], sizes, shape[d]) {
            return None;
        }
        d += 1;
    }
    proof {
        lemma_found((shape@, sizes@), (l, back, *f), m@);
    }
    Some(m)
}

} // verus!
