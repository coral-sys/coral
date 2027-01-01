//! **A row is cut at one key** (`theorem_edge_cuts`). Of a ranked row the sum of the measures from
//! a key on falls as the key grows. So there is a largest key at which it still reaches the limit,
//! the edge: what has a larger key stays, what has a smaller one goes, and of those at the edge as
//! many stay as there is room for. Integers alone: no operation of a program occurs here.
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::{one_each_token, sum_among};
use vstd::prelude::*;

verus! {

/// A row that is ranked by integers.
pub ghost struct KeyedRow {
    /// The key of each place.
    pub key: spec_fn(int) -> int,
    /// Which places take part.
    pub among: spec_fn(int) -> bool,
    /// What each counts.
    pub measure: spec_fn(int) -> int,
    /// How many places there are.
    pub n: int,
}

/// The keys are from 0 to below `top`, no measure is below 0, and places of one key that both take
/// part have one measure.
#[verifier::opaque]
pub(crate) open spec fn is_keyed(row: KeyedRow, top: int) -> bool {
    &&& row.n >= 0
    &&& forall|k: int| 0 <= k < row.n ==> 0 <= #[trigger] (row.key)(k) < top
    &&& forall|k: int| 0 <= k < row.n ==> 0 <= #[trigger] (row.measure)(k)
    &&& forall|j: int, k: int|
        0 <= j < row.n && 0 <= k < row.n && (row.among)(j) && (row.among)(k) && #[trigger] (
        row.key)(j) == #[trigger] (row.key)(k) ==> (row.measure)(j) == (row.measure)(k)
}

/// The places among them with a key of at least `u`.
pub(crate) open spec fn those_from(row: KeyedRow, u: int) -> spec_fn(int) -> bool {
    |k: int| (row.among)(k) && (row.key)(k) >= u
}

/// The measures of these together.
pub(crate) open spec fn sum_from(row: KeyedRow, u: int) -> int {
    sum_among(those_from(row, u), row.measure, row.n)
}

/// The places among them that are ranked before `t`.
pub(crate) open spec fn those_ahead(row: KeyedRow, t: int) -> spec_fn(int) -> bool {
    |k: int|
        (row.among)(k) && ((row.key)(k) > (row.key)(t) || ((row.key)(k) == (row.key)(t) && k < t))
}

/// The places among them at the key `u`.
pub(crate) open spec fn those_at(row: KeyedRow, u: int) -> spec_fn(int) -> bool {
    |k: int| (row.among)(k) && (row.key)(k) == u
}

/// **`e` is the edge of the row**: from no larger key on do the measures reach the limit, and from
/// `e` on they do, if it is not 0.
#[verifier::opaque]
pub(crate) open spec fn is_edge(row: KeyedRow, top: int, e: int, limit: int) -> bool {
    &&& 0 <= e < top && (e == 0 || sum_from(row, e) >= limit)
    &&& forall|u: int| e < u < top ==> #[trigger] sum_from(row, u) < limit
}

/// The sum over a part is no more than the sum over the whole.
pub(crate) proof fn lemma_part(
    p: spec_fn(int) -> bool,
    q: spec_fn(int) -> bool,
    f: spec_fn(int) -> int,
    n: int,
)
    requires
        forall|k: int| 0 <= k < n ==> 0 <= #[trigger] f(k),
        forall|k: int| 0 <= k < n && #[trigger] p(k) ==> q(k),
    ensures
        0 <= sum_among(p, f, n) <= sum_among(q, f, n),
    decreases n,
{
    if n > 0 {
        lemma_part(p, q, f, n - 1);
        assert(f(n - 1) >= 0);
    }
}

/// The sum over two parts that have no place in common is the two sums.
pub(crate) proof fn lemma_two_parts(
    s: spec_fn(int) -> bool,
    p: spec_fn(int) -> bool,
    q: spec_fn(int) -> bool,
    f: spec_fn(int) -> int,
    n: int,
)
    requires
        forall|k: int| 0 <= k < n ==> (#[trigger] s(k) <==> p(k) || q(k)) && !(p(k) && q(k)),
    ensures
        sum_among(s, f, n) == sum_among(p, f, n) + sum_among(q, f, n),
    decreases n,
{
    if n > 0 {
        lemma_two_parts(s, p, q, f, n - 1);
        assert(s(n - 1) <==> p(n - 1) || q(n - 1));
    }
}

/// Equal measures add up to one of them as often as there are places.
proof fn lemma_as_often(p: spec_fn(int) -> bool, f: spec_fn(int) -> int, v: int, n: int)
    requires
        forall|k: int| 0 <= k < n && #[trigger] p(k) ==> f(k) == v,
    ensures
        sum_among(p, f, n) == sum_among(p, one_each_token(), n) * v,
    decreases n,
{
    vstd::arithmetic::mul::lemma_mul_basics(v);
    if n > 0 {
        lemma_as_often(p, f, v, n - 1);
        let c = sum_among(p, one_each_token(), n - 1);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(v, c, 1);
        assert((c + 1) * v == c * v + v);
    }
}

/// Places that all stand before `t` are found among the first `t`.
proof fn lemma_first_ones(
    p: spec_fn(int) -> bool,
    q: spec_fn(int) -> bool,
    f: spec_fn(int) -> int,
    t: int,
    n: int,
)
    requires
        0 <= t <= n,
        forall|k: int| 0 <= k < n ==> (#[trigger] q(k) <==> p(k) && k < t),
    ensures
        sum_among(q, f, n) == sum_among(p, f, t),
    decreases n,
{
    if n > t {
        lemma_first_ones(p, q, f, t, n - 1);
        assert(!q(n - 1));
    } else if n > 0 {
        lemma_same_places(p, q, f, n);
    }
}

/// The sums over the same places are the same.
pub(crate) proof fn lemma_same_places(
    p: spec_fn(int) -> bool,
    q: spec_fn(int) -> bool,
    f: spec_fn(int) -> int,
    n: int,
)
    requires
        forall|k: int| 0 <= k < n ==> (#[trigger] q(k) <==> p(k)),
    ensures
        sum_among(q, f, n) == sum_among(p, f, n),
    decreases n,
{
    if n > 0 {
        lemma_same_places(p, q, f, n - 1);
        assert(q(n - 1) <==> p(n - 1));
    }
}

/// The larger the key, the less stands from it on.
pub(crate) proof fn lemma_falls(row: KeyedRow, top: int, u: int, v: int)
    requires
        is_keyed(row, top),
        u <= v,
    ensures
        0 <= sum_from(row, v) <= sum_from(row, u),
{
    reveal(is_keyed);
    lemma_part(those_from(row, v), those_from(row, u), row.measure, row.n);
}

/// What stands before a place at the edge: all above it, and its own measure for each place at the
/// edge with a lower index.
proof fn lemma_at_edge(row: KeyedRow, top: int, t: int)
    requires
        is_keyed(row, top),
        0 <= t < row.n && (row.among)(t),
    ensures
        sum_among(those_ahead(row, t), row.measure, row.n) == sum_from(row, (row.key)(t) + 1)
            + sum_among(those_at(row, (row.key)(t)), one_each_token(), t) * (row.measure)(t),
{
    let e = (row.key)(t);
    let above = those_from(row, e + 1);
    let at = those_at(row, e);
    let earlier = |k: int| at(k) && k < t;
    lemma_two_parts(those_ahead(row, t), above, earlier, row.measure, row.n);
    lemma_first_ones(at, earlier, row.measure, t, row.n);
    assert forall|k: int| 0 <= k < t && #[trigger] at(k) implies (row.measure)(k) == (row.measure)(
        t,
    ) by {
        reveal(is_keyed);
        assert((row.key)(k) == (row.key)(t));
    }
    lemma_as_often(at, row.measure, (row.measure)(t), t);
}

/// **To compare with the edge is to compare the sum before a place with the limit.**
pub(crate) proof fn theorem_edge_cuts(row: KeyedRow, top: int, e: int, limit: int, t: int)
    requires
        is_keyed(row, top) && is_edge(row, top, e, limit),
        0 <= t < row.n && (row.among)(t),
    ensures
        ({
            let k = (row.key)(t);
            let earlier = sum_among(those_at(row, e), one_each_token(), t);
            sum_among(those_ahead(row, t), row.measure, row.n) < limit <==> k > e || (k == e
                && sum_from(row, e + 1) + earlier * (row.measure)(t) < limit)
        }),
{
    let k = (row.key)(t);
    reveal(is_edge);
    assert(0 <= k < top && forall|j: int| 0 <= j < row.n ==> 0 <= #[trigger] (row.measure)(j)) by {
        reveal(is_keyed);
    }
    if k > e {
        lemma_part(those_ahead(row, t), those_from(row, k), row.measure, row.n);
        assert(sum_from(row, k) < limit);
    } else if k == e {
        lemma_at_edge(row, top, t);
    } else {
        lemma_part(those_from(row, e), those_ahead(row, t), row.measure, row.n);
        assert(sum_from(row, e) >= limit);
    }
}

} // verus!
