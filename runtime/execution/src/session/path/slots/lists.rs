//! Lemmas about lists and their multisets: what about a filter, a map or a pair of indices depends
//! only on which elements a list has. The slots reorder their lists freely, so the lemmas in
//! `slots` count and compare them with these.
#[cfg(verus_keep_ghost)]
use {
    vstd::multiset::{group_multiset_axioms, Multiset},
    vstd::seq_lib::{
        to_multiset_build, to_multiset_contains, to_multiset_insert, to_multiset_len,
        to_multiset_remove,
    },
};
use vstd::prelude::*;

verus! {

/// Filtering a list with one more element.
pub(in crate::session::path) proof fn lemma_filter_push<X>(s: Seq<X>, x: X, p: spec_fn(X) -> bool)
    ensures
        s.push(x).filter(p) == if p(x) {
            s.filter(p).push(x)
        } else {
            s.filter(p)
        },
{
    reveal(Seq::filter);
    assert(s.push(x).drop_last() =~= s);
}

/// The multiset of two lists joined.
pub(in crate::session::path) proof fn lemma_joined<X>(a: Seq<X>, b: Seq<X>)
    ensures
        (a + b).to_multiset() == a.to_multiset().add(b.to_multiset()),
{
    vstd::seq_lib::lemma_multiset_commutative(a, b);
}

/// Each element of a part is an element of the whole.
pub(in crate::session::path) proof fn lemma_part_has<X>(a: Seq<X>, b: Seq<X>, x: X)
    requires
        b.to_multiset().subset_of(a.to_multiset()),
        b.contains(x),
    ensures
        a.contains(x),
{
    to_multiset_contains(a, x);
    to_multiset_contains(b, x);
}

/// Two indices of a part correspond to two different indices of the whole, with the same elements.
pub(in crate::session::path) proof fn lemma_two_places<X>(
    a: Seq<X>,
    b: Seq<X>,
    i: int,
    j: int,
) -> (ij: (int, int))
    requires
        b.to_multiset().subset_of(a.to_multiset()),
        0 <= i < b.len() && 0 <= j < b.len() && i != j,
    ensures
        0 <= ij.0 < a.len() && 0 <= ij.1 < a.len() && ij.0 != ij.1,
        a[ij.0] == b[i] && a[ij.1] == b[j],
{
    broadcast use group_multiset_axioms;

    lemma_part_has(a, b, b[i]);
    let i2 = choose|i2: int| 0 <= i2 < a.len() && a[i2] == b[i];
    if b[i] != b[j] {
        lemma_part_has(a, b, b[j]);
        let j2 = choose|j2: int| 0 <= j2 < a.len() && a[j2] == b[j];
        (i2, j2)
    } else {
        let (a1, b1, x) = (a.remove(i2), b.remove(i), b[j]);
        let j1 = if j < i {
            j
        } else {
            j - 1
        };
        assert(b1[j1] == x);
        to_multiset_remove(a, i2);
        to_multiset_remove(b, i);
        to_multiset_contains(b1, x);
        to_multiset_contains(a1, x);
        assert(a1.contains(x));
        let k = choose|k: int| 0 <= k < a1.len() && a1[k] == x;
        (
            i2,
            if k < i2 {
                k
            } else {
                k + 1
            },
        )
    }
}

/// Mapping two lists with the same elements gives lists with the same elements.
pub(in crate::session::path) proof fn lemma_same_map<X, Y>(a: Seq<X>, b: Seq<X>, g: spec_fn(X) -> Y)
    requires
        a.to_multiset() == b.to_multiset(),
    ensures
        a.map_values(g).to_multiset() == b.map_values(g).to_multiset(),
    decreases a.len(),
{
    broadcast use group_multiset_axioms;

    to_multiset_len(a);
    to_multiset_len(b);
    if a.len() == 0 {
        assert(a.map_values(g) =~= b.map_values(g));
    } else {
        let (x, a1) = (a.last(), a.drop_last());
        assert(a =~= a1.push(x));
        to_multiset_build(a1, x);
        to_multiset_contains(a, x);
        to_multiset_contains(b, x);
        assert(a[a.len() - 1] == x && a.contains(x));
        let i = choose|i: int| 0 <= i < b.len() && b[i] == x;
        let b1 = b.remove(i);
        to_multiset_remove(b, i);
        assert(b1.to_multiset() =~= a1.to_multiset());
        lemma_same_map(a1, b1, g);
        assert(a.map_values(g) =~= a1.map_values(g).push(g(x)));
        assert(b.map_values(g) =~= b1.map_values(g).insert(i, g(x)));
        to_multiset_build(a1.map_values(g), g(x));
        to_multiset_insert(b1.map_values(g), i, g(x));
    }
}

/// Mapping a list that splits into two parts gives the mapped parts together.
pub(in crate::session::path) proof fn lemma_split_map<X, Y>(
    a: Seq<X>,
    b: Seq<X>,
    c: Seq<X>,
    g: spec_fn(X) -> Y,
)
    requires
        a.to_multiset() == b.to_multiset().add(c.to_multiset()),
    ensures
        a.map_values(g).to_multiset() == b.map_values(g).to_multiset().add(
            c.map_values(g).to_multiset(),
        ),
{
    lemma_joined(b, c);
    lemma_same_map(a, b + c, g);
    assert((b + c).map_values(g) =~= b.map_values(g) + c.map_values(g));
    lemma_joined(b.map_values(g), c.map_values(g));
}

/// In two lists with the same elements, the same number of elements pass a test.
proof fn lemma_same_count<X>(a: Seq<X>, b: Seq<X>, p: spec_fn(X) -> bool)
    requires
        a.to_multiset() == b.to_multiset(),
    ensures
        a.filter(p).len() == b.filter(p).len(),
    decreases a.len(),
{
    broadcast use group_multiset_axioms;

    to_multiset_len(a);
    to_multiset_len(b);
    if a.len() == 0 {
        assert(a =~= b);
    } else {
        let (x, a1) = (a.last(), a.drop_last());
        assert(a =~= a1.push(x));
        to_multiset_build(a1, x);
        to_multiset_contains(a, x);
        to_multiset_contains(b, x);
        assert(a[a.len() - 1] == x && a.contains(x));
        let i = choose|i: int| 0 <= i < b.len() && b[i] == x;
        let (b1, l, r) = (b.remove(i), b.take(i), b.skip(i + 1));
        to_multiset_remove(b, i);
        assert(b1.to_multiset() =~= a1.to_multiset());
        lemma_same_count(a1, b1, p);
        lemma_filter_push(a1, x, p);
        assert(b1 =~= l + r);
        assert(b =~= l.push(x) + r);
        Seq::filter_distributes_over_add(l, r, p);
        Seq::filter_distributes_over_add(l.push(x), r, p);
        lemma_filter_push(l, x, p);
    }
}

/// In a list that splits into two parts, the number that pass a test is the sum over the parts.
pub(in crate::session::path) proof fn lemma_split_count<X>(
    a: Seq<X>,
    b: Seq<X>,
    c: Seq<X>,
    p: spec_fn(X) -> bool,
)
    requires
        a.to_multiset() == b.to_multiset().add(c.to_multiset()),
    ensures
        a.filter(p).len() == b.filter(p).len() + c.filter(p).len(),
{
    lemma_joined(b, c);
    lemma_same_count(a, b + c, p);
    Seq::filter_distributes_over_add(b, c, p);
}

/// Filtering by `q`, mapping by `g` and filtering by `p` keeps as many elements as filtering by
/// both tests at once.
pub(in crate::session::path) proof fn lemma_count_through<X, Y>(
    s: Seq<X>,
    q: spec_fn(X) -> bool,
    g: spec_fn(X) -> Y,
    p: spec_fn(Y) -> bool,
    both: spec_fn(X) -> bool,
)
    requires
        forall|x: X| #[trigger] both(x) == (q(x) && p(g(x))),
    ensures
        s.filter(q).map_values(g).filter(p).len() == s.filter(both).len(),
    decreases s.len(),
{
    if s.len() == 0 {
        reveal(Seq::filter);
    } else {
        let (x, s1) = (s.last(), s.drop_last());
        assert(s =~= s1.push(x));
        lemma_count_through(s1, q, g, p, both);
        lemma_filter_push(s1, x, q);
        lemma_filter_push(s1, x, both);
        if q(x) {
            assert(s.filter(q).map_values(g) =~= s1.filter(q).map_values(g).push(g(x)));
            lemma_filter_push(s1.filter(q).map_values(g), g(x), p);
        }
        assert(both(x) == (q(x) && p(g(x))));
    }
}

/// The same without the first filter.
pub(in crate::session::path) proof fn lemma_count_map<X, Y>(
    s: Seq<X>,
    g: spec_fn(X) -> Y,
    p: spec_fn(Y) -> bool,
    both: spec_fn(X) -> bool,
)
    requires
        forall|x: X| #[trigger] both(x) == p(g(x)),
    ensures
        s.map_values(g).filter(p).len() == s.filter(both).len(),
    decreases s.len(),
{
    if s.len() == 0 {
        reveal(Seq::filter);
    } else {
        let (x, s1) = (s.last(), s.drop_last());
        assert(s =~= s1.push(x));
        lemma_count_map(s1, g, p, both);
        lemma_filter_push(s1, x, both);
        assert(s.map_values(g) =~= s1.map_values(g).push(g(x)));
        lemma_filter_push(s1.map_values(g), g(x), p);
        assert(both(x) == p(g(x)));
    }
}

/// For two tests that exclude each other, what passes either is what passes one together with what
/// passes the other.
pub(in crate::session::path) proof fn lemma_either<X, Y>(
    s: Seq<X>,
    p: spec_fn(X) -> bool,
    q: spec_fn(X) -> bool,
    r: spec_fn(X) -> bool,
    g: spec_fn(X) -> Y,
)
    requires
        forall|x: X| #[trigger] r(x) == (p(x) || q(x)) && !(p(x) && q(x)),
    ensures
        s.filter(r).map_values(g).to_multiset() == s.filter(p).map_values(g).to_multiset().add(
            s.filter(q).map_values(g).to_multiset(),
        ),
    decreases s.len(),
{
    broadcast use group_multiset_axioms;

    if s.len() == 0 {
        reveal(Seq::filter);
        assert(s.filter(r).map_values(g) =~= Seq::<Y>::empty() && s.filter(p).map_values(g)
            =~= Seq::<Y>::empty() && s.filter(q).map_values(g) =~= Seq::<Y>::empty());
        to_multiset_len(Seq::<Y>::empty());
        assert(Seq::<Y>::empty().to_multiset() =~= Multiset::empty());
    } else {
        let (x, s1) = (s.last(), s.drop_last());
        assert(s =~= s1.push(x));
        lemma_either(s1, p, q, r, g);
        assert(r(x) == (p(x) || q(x)) && !(p(x) && q(x)));
        lemma_pick_push(s1, x, p, g);
        lemma_pick_push(s1, x, q, g);
        lemma_pick_push(s1, x, r, g);
        assert(s.filter(r).map_values(g).to_multiset() =~= s.filter(p).map_values(
            g,
        ).to_multiset().add(s.filter(q).map_values(g).to_multiset()));
    }
}

/// Filtering and mapping a list with one more element.
proof fn lemma_pick_push<X, Y>(s: Seq<X>, x: X, p: spec_fn(X) -> bool, g: spec_fn(X) -> Y)
    ensures
        s.push(x).filter(p).map_values(g).to_multiset() == if p(x) {
            s.filter(p).map_values(g).to_multiset().insert(g(x))
        } else {
            s.filter(p).map_values(g).to_multiset()
        },
{
    lemma_filter_push(s, x, p);
    if p(x) {
        assert(s.filter(p).push(x).map_values(g) =~= s.filter(p).map_values(g).push(g(x)));
        to_multiset_build(s.filter(p).map_values(g), g(x));
    }
}

/// Two tests that agree on every element of a list keep the same elements.
pub(in crate::session::path) proof fn lemma_filter_same<X>(
    s: Seq<X>,
    p: spec_fn(X) -> bool,
    q: spec_fn(X) -> bool,
)
    requires
        forall|i: int| 0 <= i < s.len() ==> p(#[trigger] s[i]) == q(s[i]),
    ensures
        s.filter(p) == s.filter(q),
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        assert forall|i: int| 0 <= i < s.drop_last().len() implies p(#[trigger] s.drop_last()[i])
            == q(s.drop_last()[i]) by {
            assert(s.drop_last()[i] == s[i]);
        }
        lemma_filter_same(s.drop_last(), p, q);
        assert(p(s[s.len() - 1]) == q(s[s.len() - 1]));
    }
}

/// A test that every element passes keeps the whole list.
pub(in crate::session::path) proof fn lemma_filter_all<X>(s: Seq<X>, p: spec_fn(X) -> bool)
    requires
        forall|i: int| 0 <= i < s.len() ==> p(#[trigger] s[i]),
    ensures
        s.filter(p) == s,
    decreases s.len(),
{
    reveal(Seq::filter);
    if s.len() > 0 {
        let less = s.drop_last();
        assert forall|i: int| 0 <= i < less.len() implies p(#[trigger] less[i]) by {
            assert(less[i] == s[i]);
        }
        lemma_filter_all(less, p);
        assert(p(s[s.len() - 1]));
        assert(less.push(s.last()) =~= s);
    } else {
        assert(s.filter(p) =~= s);
    }
}

/// A test that no element passes keeps nothing.
pub(in crate::session::path) proof fn lemma_filter_none<X>(s: Seq<X>, p: spec_fn(X) -> bool)
    requires
        forall|i: int| 0 <= i < s.len() ==> !p(#[trigger] s[i]),
    ensures
        s.filter(p) == Seq::<X>::empty(),
{
    s.lemma_filter_len(p);
    if s.filter(p).len() > 0 {
        let x = s.filter(p)[0];
        s.lemma_filter_pred(p, 0);
        s.lemma_filter_contains_rev(p, x);
        let i = choose|i: int| 0 <= i < s.len() && s[i] == x;
        assert(!p(s[i]));
    }
    assert(s.filter(p) =~= Seq::<X>::empty());
}

/// Any test equal to `q`, however it is written, keeps the same elements.
pub(in crate::session::path) proof fn lemma_any_filter<X>(s: Seq<X>, q: spec_fn(X) -> bool)
    ensures
        forall|p: spec_fn(X) -> bool|
            (forall|x: X| #[trigger] p(x) == q(x)) ==> #[trigger] s.filter(p) == s.filter(q),
{
    assert forall|p: spec_fn(X) -> bool|
        (forall|x: X| #[trigger] p(x) == q(x)) implies #[trigger] s.filter(p) == s.filter(q) by {
        lemma_filter_same(s, p, q);
    }
}

/// Any map equal to `g` gives the same list.
pub(in crate::session::path) proof fn lemma_any_map<X, Y>(s: Seq<X>, g: spec_fn(X) -> Y)
    ensures
        forall|h: spec_fn(X) -> Y|
            (forall|x: X| #[trigger] h(x) == g(x)) ==> #[trigger] s.map_values(h) == s.map_values(
                g,
            ),
{
    assert forall|h: spec_fn(X) -> Y|
        (forall|x: X| #[trigger] h(x) == g(x)) implies #[trigger] s.map_values(h) == s.map_values(
        g,
    ) by {
        assert(s.map_values(h) =~= s.map_values(g));
    }
}

/// The lists that `g` gives for each element, joined in order.
pub(in crate::session::path) open spec fn flat<X, Y>(xs: Seq<X>, g: spec_fn(X) -> Seq<Y>) -> Seq<Y>
    decreases xs.len(),
{
    if xs.len() == 0 {
        Seq::empty()
    } else {
        flat(xs.drop_last(), g) + g(xs.last())
    }
}

/// `flat` equals `flatten` of the mapped list.
pub(in crate::session::path) proof fn lemma_flat<X, Y>(xs: Seq<X>, g: spec_fn(X) -> Seq<Y>)
    ensures
        xs.map_values(g).flatten() == flat(xs, g),
    decreases xs.len(),
{
    if xs.len() > 0 {
        lemma_flat(xs.drop_last(), g);
        let less = xs.drop_last().map_values(g);
        assert(xs.map_values(g) =~= less.push(g(xs.last())));
        less.lemma_flatten_push(g(xs.last()));
    }
}

/// `flat` contains each element of each list in it.
pub(in crate::session::path) proof fn lemma_flat_has<X, Y>(
    xs: Seq<X>,
    g: spec_fn(X) -> Seq<Y>,
    i: int,
    y: Y,
)
    requires
        0 <= i < xs.len(),
        g(xs[i]).contains(y),
    ensures
        flat(xs, g).contains(y),
    decreases xs.len(),
{
    let (a, b) = (flat(xs.drop_last(), g), g(xs.last()));
    if i == xs.len() - 1 {
        let q = choose|q: int| 0 <= q < b.len() && b[q] == y;
        assert((a + b)[a.len() + q] == y);
    } else {
        assert(xs.drop_last()[i] == xs[i]);
        lemma_flat_has(xs.drop_last(), g, i, y);
        let q = choose|q: int| 0 <= q < a.len() && a[q] == y;
        assert((a + b)[q] == y);
    }
}

} // verus!
