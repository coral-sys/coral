//! **What a sort does to a line** (`sorted` of `meaning/ops.rs`): it puts its places in an
//! order. By keys that can be compared it is the order of the keys, the larger first and of equal
//! ones the earlier; by integers that are not known it is some order of the run's own.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Order};
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::set_lib::{lemma_int_range, lemma_subset_equality, set_int_range};
use vstd::prelude::*;

verus! {

/// Of two different places of the line one comes first, and that is an order.
#[verifier::opaque]
pub(crate) open spec fn has_order(ks: Seq<HloNum>) -> bool {
    &&& forall|m: int, k: int|
        0 <= m < ks.len() && 0 <= k < ks.len() && m != k ==> #[trigger] ahead(ks, m, k) != ahead(
            ks,
            k,
            m,
        )
    &&& forall|m: int| 0 <= m < ks.len() ==> !#[trigger] ahead(ks, m, m)
    &&& forall|m: int, k: int, l: int|
        0 <= m < ks.len() && 0 <= k < ks.len() && 0 <= l < ks.len() && #[trigger] ahead(ks, m, k)
            && #[trigger] ahead(ks, k, l) ==> ahead(ks, m, l)
}

/// Keys that can be compared have an order.
pub(crate) proof fn lemma_comparable(ks: Seq<HloNum>)
    requires
        comparable(ks),
    ensures
        has_order(ks),
{
    reveal(has_order);
    reveal(compared_keys);
    reveal(compared);
    assert forall|m: int, k: int|
        0 <= m < ks.len() && 0 <= k < ks.len() implies #[trigger] compared_keys(
        Order::Eq,
        ks[m],
        ks[k],
    ) is Int by {
        reveal(comparable);
    }
    assert forall|m: int, k: int|
        0 <= m < ks.len() && 0 <= k < ks.len() && m != k implies #[trigger] ahead(ks, m, k)
        != ahead(ks, k, m) by {
        assert(compared_keys(Order::Eq, ks[m], ks[k]) is Int);
    }
    assert forall|m: int| 0 <= m < ks.len() implies !#[trigger] ahead(ks, m, m) by {
        assert(compared_keys(Order::Eq, ks[m], ks[m]) is Int);
    }
    assert forall|m: int, k: int, l: int|
        0 <= m < ks.len() && 0 <= k < ks.len() && 0 <= l < ks.len() && #[trigger] ahead(ks, m, k)
            && #[trigger] ahead(ks, k, l) implies ahead(ks, m, l) by {
        assert(compared_keys(Order::Eq, ks[m], ks[k]) is Int);
        assert(compared_keys(Order::Eq, ks[k], ks[l]) is Int);
        assert(compared_keys(Order::Eq, ks[m], ks[l]) is Int);
    }
}

/// What comes before a place comes before all behind it, and the place itself too.
proof fn lemma_fewer_ahead(ks: Seq<HloNum>, m: int, k: int, n: int)
    requires
        has_order(ks),
        0 <= m < ks.len(),
        0 <= k < ks.len(),
        0 <= n <= ks.len(),
        ahead(ks, m, k),
    ensures
        many_ahead(ks, m, n) + (if m < n {
            1int
        } else {
            0
        }) <= many_ahead(ks, k, n),
    decreases n,
{
    reveal(has_order);
    if n > 0 {
        lemma_fewer_ahead(ks, m, k, n - 1);
        assert(!ahead(ks, m, m));
        if ahead(ks, n - 1, m) {
            assert(ahead(ks, n - 1, k));
        }
    }
}

/// There are no more before a place than the others.
proof fn lemma_most_ahead(ks: Seq<HloNum>, k: int, n: int)
    requires
        has_order(ks),
        0 <= k < ks.len(),
        0 <= n <= ks.len(),
    ensures
        0 <= many_ahead(ks, k, n) + (if k < n {
            1int
        } else {
            0
        }) <= n,
        0 <= many_ahead(ks, k, n),
    decreases n,
{
    reveal(has_order);
    if n > 0 {
        lemma_most_ahead(ks, k, n - 1);
        assert(!ahead(ks, k, k));
    }
}

/// How many come before place `k`: where it goes.
pub(crate) open spec fn goes_behind(ks: Seq<HloNum>, k: int) -> int {
    many_ahead(ks, k, ks.len() as int)
}

/// The first `n` have the place that goes to `j`, if one of them does.
proof fn lemma_found(ks: Seq<HloNum>, j: int, n: int, k: int)
    requires
        0 <= k < n <= ks.len(),
        goes_behind(ks, k) == j,
    ensures
        come_to(ks, j, n) is Some,
        0 <= come_to(ks, j, n)->0 < n,
        goes_behind(ks, come_to(ks, j, n)->0) == j,
    decreases n,
{
    if goes_behind(ks, n - 1) != j {
        lemma_found(ks, j, n - 1, k);
    }
}

/// To each place one goes.
proof fn lemma_each_is_taken(ks: Seq<HloNum>, j: int) -> (k: int)
    requires
        has_order(ks),
        0 <= j < ks.len(),
    ensures
        0 <= k < ks.len(),
        goes_behind(ks, k) == j,
{
    let n = ks.len();
    let all = Seq::new(n, |k: int| goes_behind(ks, k));
    assert(all.no_duplicates()) by {
        assert forall|a: int, b: int| 0 <= a < n && 0 <= b < n && a != b implies all[a]
            != all[b] by {
            reveal(has_order);
            if ahead(ks, a, b) {
                lemma_fewer_ahead(ks, a, b, n as int);
            } else {
                assert(ahead(ks, b, a));
                lemma_fewer_ahead(ks, b, a, n as int);
            }
        }
    }
    all.unique_seq_to_set();
    all.to_set_ensures();
    let places = set_int_range(0, n as int);
    lemma_int_range(0, n as int);
    assert(all.to_set().subset_of(places)) by {
        assert forall|x: int| all.to_set().contains(x) implies places.contains(x) by {
            assert(all.contains(x));
            let a = choose|a: int| 0 <= a < all.len() && all[a] == x;
            lemma_most_ahead(ks, a, n as int);
        }
    }
    lemma_subset_equality(all.to_set(), places);
    assert(places.contains(j));
    assert(all.contains(j));
    choose|k: int| 0 <= k < all.len() && all[k] == j
}

/// The order that sorts the keys.
pub(crate) open spec fn sorting(ks: Seq<HloNum>) -> Seq<int> {
    Seq::new(ks.len(), |j: int| come_to(ks, j, ks.len() as int)->0)
}

/// **It is an order, and the keys stand in it.**
pub(crate) proof fn lemma_sorting(ks: Seq<HloNum>)
    requires
        has_order(ks),
    ensures
        is_order(sorting(ks), ks.len()),
        forall|j: int|
            0 <= j < ks.len() ==> #[trigger] come_to(ks, j, ks.len() as int) == Some(
                sorting(ks)[j],
            ),
        forall|a: int, b: int|
            0 <= a < b < ks.len() ==> ahead(
                ks,
                #[trigger] sorting(ks)[a],
                #[trigger] sorting(ks)[b],
            ),
{
    reveal(is_order);
    let (n, o) = (ks.len() as int, sorting(ks));
    assert forall|j: int| 0 <= j < n implies #[trigger] come_to(ks, j, n) == Some(o[j]) && 0 <= o[j]
        < n && goes_behind(ks, o[j]) == j by {
        let k = lemma_each_is_taken(ks, j);
        lemma_found(ks, j, n, k);
    }
    assert forall|j: int| 0 <= j < n implies 0 <= #[trigger] o[j] < n && goes_behind(ks, o[j])
        == j by {
        assert(come_to(ks, j, n) == Some(o[j]));
    }
    assert forall|a: int, b: int| 0 <= a < b < n implies ahead(
        ks,
        #[trigger] o[a],
        #[trigger] o[b],
    ) by {
        assert(goes_behind(ks, o[a]) == a && goes_behind(ks, o[b]) == b);
        reveal(has_order);
        if !ahead(ks, o[a], o[b]) {
            assert(ahead(ks, o[b], o[a]));
            lemma_fewer_ahead(ks, o[b], o[a], n);
        }
    }
    assert(o.no_duplicates()) by {
        assert forall|a: int, b: int| 0 <= a < n && 0 <= b < n && a != b implies o[a] != o[b] by {
            assert(goes_behind(ks, o[a]) == a && goes_behind(ks, o[b]) == b);
        }
    }
}

/// Keys of which the same come before the same have one order.
pub(crate) proof fn lemma_same_sorting(ks: Seq<HloNum>, ls: Seq<HloNum>)
    requires
        ks.len() == ls.len(),
        forall|m: int, k: int|
            0 <= m < ks.len() && 0 <= k < ks.len() ==> #[trigger] ahead(ks, m, k) == ahead(
                ls,
                m,
                k,
            ),
    ensures
        sorting(ks) == sorting(ls),
{
    let n = ks.len() as int;
    assert forall|j: int| 0 <= j < n implies come_to(ks, j, n) == come_to(ls, j, n) by {
        lemma_same_come(ks, ls, j, n);
    }
    assert(sorting(ks) =~= sorting(ls));
}

/// As many come before a key.
proof fn lemma_same_ahead(ks: Seq<HloNum>, ls: Seq<HloNum>, k: int, n: int)
    requires
        0 <= k < ks.len(),
        n <= ks.len(),
        forall|m: int, k: int|
            0 <= m < ks.len() && 0 <= k < ks.len() ==> #[trigger] ahead(ks, m, k) == ahead(
                ls,
                m,
                k,
            ),
    ensures
        many_ahead(ks, k, n) == many_ahead(ls, k, n),
    decreases n,
{
    if n > 0 {
        lemma_same_ahead(ks, ls, k, n - 1);
        assert(ahead(ks, n - 1, k) == ahead(ls, n - 1, k));
    }
}

/// The same one comes to each place.
proof fn lemma_same_come(ks: Seq<HloNum>, ls: Seq<HloNum>, j: int, n: int)
    requires
        ks.len() == ls.len(),
        n <= ks.len(),
        forall|m: int, k: int|
            0 <= m < ks.len() && 0 <= k < ks.len() ==> #[trigger] ahead(ks, m, k) == ahead(
                ls,
                m,
                k,
            ),
    ensures
        come_to(ks, j, n) == come_to(ls, j, n),
    decreases n,
{
    if n > 0 {
        lemma_same_ahead(ks, ls, n - 1, ks.len() as int);
        lemma_same_come(ks, ls, j, n - 1);
    }
}

/// The order in which chip `c` puts the line `at_line` of `keys`, in sort `at`.
pub(crate) open spec fn order_of(
    w: RunStart,
    at: int,
    keys: HloValue,
    c: int,
    at_line: HloIndex,
) -> Seq<int> {
    let ks = line(keys, c, at_line.push(0));
    if comparable(ks) {
        sorting(ks)
    } else {
        (w.own.orders)(at, c, at_line, ks.len())
    }
}

/// **A sort by integers puts each line in an order, whatever they are**: element `j` of the line is
/// the one that stood at place `o[j]`, in every operand of the sort.
pub(crate) proof fn lemma_puts_in_order(
    w: RunStart,
    at: int,
    keys: HloValue,
    c: int,
    at_line: HloIndex,
)
    requires
        is_own(w.own),
        !float_format(keys.ty.element),
        keys.ty.shape.len() > 0,
    ensures
        ({
            let (o, n) = (order_of(w, at, keys, c, at_line), keys.ty.shape.last() as nat);
            &&& is_order(o, n)
            &&& forall|j: int|
                0 <= j < n ==> #[trigger] comes_from(w, at, keys, c, at_line.push(j)) == Some(o[j])
        }),
{
    reveal(is_order);
    let n = keys.ty.shape.last() as nat;
    let ks = line(keys, c, at_line.push(0));
    let o = order_of(w, at, keys, c, at_line);
    assert(ks.len() == n);
    if comparable(ks) {
        lemma_comparable(ks);
        lemma_sorting(ks);
    } else {
        reveal(are_orders);
        assert(is_order((w.own.orders)(at, c, at_line, n), n));
    }
    assert forall|j: int| 0 <= j < n implies #[trigger] comes_from(w, at, keys, c, at_line.push(j))
        == Some(o[j]) by {
        let i = at_line.push(j);
        assert(i.drop_last() =~= at_line && at_line.push(0).drop_last() =~= at_line);
        assert(line(keys, c, i) =~= ks);
        if comparable(ks) {
            assert(come_to(ks, j, n as int) == Some(sorting(ks)[j]));
        }
    }
}

} // verus!
