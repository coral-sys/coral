//! **The list of tiles has each choice once, in a tile of its own expert** (`lemma_all_tiles`):
//! whatever each choice adds, the sum over the places of all tiles is the sum over the choices that
//! are of the chip's experts. It is of whole numbers and of sums over the exact reals, and nothing
//! of a program is in this file.
//!
//! The choices stand in an order `o` in which their keys do not fall (`in_order_of_keys`), so
//! those of expert `e` are at the places from `begins(e)` to `begins(e + 1)`. A tile begins where
//! the one before it ends, and the last one ends where the chip's choices end.
#[cfg(verus_keep_ghost)]
use super::{choice::lemma_place_in, tile_list::*};
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::is_order;
#[cfg(verus_keep_ghost)]
use crate::proofs::places_of_truths::*;
#[cfg(verus_keep_ghost)]
use coral_math::sum::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
    lemma_mul_is_distributive_sub,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Sums in another order
/// The terms of `f` in order `o`.
pub(crate) open spec fn by_order(o: Seq<int>, f: spec_fn(int) -> real) -> spec_fn(int) -> real {
    |j: int| f(o[j])
}

/// **A sum does not change by the order of its terms.**
pub(crate) proof fn lemma_reordered(o: Seq<int>, n: nat, f: spec_fn(int) -> real)
    requires
        is_order(o, n),
    ensures
        sum_range(by_order(o, f), 0, n as int) == sum_range(f, 0, n as int),
{
    reveal(is_order);
    let m = n as int;
    let at = |j: int, q: int|
        if o[j] == q {
            f(q)
        } else {
            0real
        };
    let (left, right) = (
        |j: int| sum_range(|q: int| at(j, q), 0, m),
        |q: int| sum_range(|j: int| at(j, q), 0, m),
    );
    lemma_sum_range_swap(at, m, m);
    assert forall|j: int| 0 <= j < m implies #[trigger] left(j) == by_order(o, f)(j) by {
        assert(0 <= o[j] < n);
        lemma_sum_range_one(|q: int| at(j, q), 0, m, o[j]);
    }
    lemma_sum_range_ext(left, by_order(o, f), 0, m);
    assert forall|q: int| 0 <= q < m implies #[trigger] right(q) == f(q) by {
        let k = lemma_place_in(o, n, q);
        let column = |j: int| at(j, q);
        assert forall|j: int| 0 <= j < m && j != k implies #[trigger] column(j) == 0real by {
            assert(o[j] != o[k]);
        }
        lemma_sum_range_one(column, 0, m, k);
    }
    lemma_sum_range_ext(right, f, 0, m);
}

/// A count as a sum.
proof fn lemma_count_real(p: spec_fn(int) -> bool, n: int)
    requires
        0 <= n,
    ensures
        sum_range(
            |k: int|
                if p(k) {
                    1real
                } else {
                    0real
                },
            0,
            n,
        ) == count(p, n) as real,
    decreases n,
{
    let f = |k: int|
        if p(k) {
            1real
        } else {
            0real
        };
    if 0 < n {
        lemma_count_real(p, n - 1);
        lemma_sum_range_last(f, 0, n);
    } else {
        lemma_sum_range_empty(f, 0, n);
    }
}

/// **Nor does a count.**
proof fn lemma_count_reordered(o: Seq<int>, n: nat, p: spec_fn(int) -> bool)
    requires
        is_order(o, n),
    ensures
        count(|j: int| p(o[j]), n as int) == count(p, n as int),
{
    reveal(is_order);
    let f = |k: int|
        if p(k) {
            1real
        } else {
            0real
        };
    let moved = |j: int| p(o[j]);
    let g = |j: int|
        if moved(j) {
            1real
        } else {
            0real
        };
    lemma_reordered(o, n, f);
    lemma_sum_range_ext(by_order(o, f), g, 0, n as int);
    lemma_count_real(p, n as int);
    lemma_count_real(moved, n as int);
}

// ---------------------------------------------------------------- The choices by their keys
/// `o` is an order of the choices in which their keys do not fall.
#[verifier::opaque]
pub(crate) open spec fn in_order_of_keys(x: Keys, o: Seq<int>) -> bool {
    &&& is_order(o, x.n as nat)
    &&& forall|a: int, b: int|
        0 <= a <= b < x.n ==> (x.key)(#[trigger] o[a]) <= (x.key)(#[trigger] o[b])
}

/// **Those of the experts before `e` stand in front**, as many as they are.
proof fn lemma_stand_in_front(x: Keys, o: Seq<int>, e: int, p: int)
    requires
        x.right() && in_order_of_keys(x, o) && 0 <= e && 0 <= p < x.n,
    ensures
        (x.key)(o[p]) < e <==> p < x.begins(e),
{
    reveal(in_order_of_keys);
    let h = |a: int| (x.key)(o[a]);
    let before = x.below(e);
    lemma_in_front(h, e - 1, x.n);
    lemma_all_counted(x, e);
    lemma_count_reordered(o, x.n as nat, before);
    lemma_count_same(|a: int| h(a) <= e - 1, |j: int| before(o[j]), x.n);
    assert(h(p) <= e - 1 <==> p < count(|a: int| h(a) <= e - 1, x.n));
}

// ---------------------------------------------------------------- The tiles behind one another
/// Experts that fill no tile have no choice.
proof fn lemma_none_between(x: Keys, a: int, b: int)
    requires
        x.right() && 0 <= a <= b <= x.k && x.starts(a) == x.starts(b),
    ensures
        x.begins(a) == x.begins(b),
    decreases b,
{
    if a < b {
        assert forall|e: int| 0 <= e < b implies 0 <= #[trigger] x.tiles_of()(e) by {
            lemma_tiles_hold(x, e);
        }
        lemma_total_grows(x.tiles_of(), a, b - 1);
        lemma_tiles_hold(x, b - 1);
        assert(x.starts(b) == x.starts(b - 1) + x.tiles_of()(b - 1));
        assert(x.tiles_of()(b - 1) == 0);
        assert(x.m * 0 == 0);
        assert(x.begins(b) == x.begins(b - 1) + x.names_of()(b - 1));
        lemma_none_between(x, a, b - 1);
    }
}

/// Where tile `u` ends: behind its `m` places where its expert has another tile, else behind that
/// expert's last choice.
proof fn lemma_tile_end(x: Keys, u: int)
    requires
        x.right() && 0 <= u < x.last(),
    ensures
        ({
            let e = x.expert_of(u);
            &&& 0 <= e < x.k && x.starts(e) <= u < x.starts(e + 1)
            &&& tile_begin(x, u) == x.begins(e) + x.before(u, e)
            &&& tile_expert(x, u) == e
            &&& tile_begin(x, u) + tile_size(x, u) == if u + 1 < x.starts(e + 1) {
                x.begins(e) + x.before(u + 1, e)
            } else {
                x.begins(e + 1)
            }
        }),
{
    let e = x.expert_of(u);
    lemma_one_expert(x, u);
    assert(x.is_of(u, e));
    lemma_its_places(x, u);
    lemma_tiles_hold(x, e);
    let (d, tiles, own) = (u - x.starts(e), x.tiles_of()(e), x.names_of()(e));
    assert(x.used(u) == u);
    assert(x.starts(e + 1) == x.starts(e) + tiles && x.begins(e + 1) == x.begins(e) + own);
    lemma_mul_is_distributive_add_other_way(x.m, d, 1);
    lemma_mul_is_distributive_sub(x.m, tiles, 1);
    lemma_mul_is_commutative(x.m, tiles - 1);
    if u + 1 < x.starts(e + 1) {
        lemma_mul_inequality(d + 1, tiles - 1, x.m);
    } else {
        assert(d == tiles - 1);
    }
}

/// **A tile begins where the one before it ends**, the first one at 0, and the last one ends where
/// the chip's choices do.
proof fn lemma_behind(x: Keys, u: int)
    requires
        x.right() && 0 <= u < x.last(),
    ensures
        u == 0 ==> tile_begin(x, u) == 0,
        tile_begin(x, u) + tile_size(x, u) == if u + 1 < x.last() {
            tile_begin(x, u + 1)
        } else {
            x.begins(x.k)
        },
{
    let e = x.expert_of(u);
    lemma_tile_end(x, u);
    assert forall|d: int| 0 <= d < x.k implies 0 <= #[trigger] x.tiles_of()(d) by {
        lemma_tiles_hold(x, d);
    }
    lemma_total_grows(x.tiles_of(), 0, e);
    lemma_total_grows(x.tiles_of(), e + 1, x.k);
    if u == 0 {
        lemma_none_between(x, 0, e);
        assert(0 * x.m == 0);
    }
    if u + 1 < x.last() {
        let f = x.expert_of(u + 1);
        lemma_one_expert(x, u + 1);
        lemma_tile_end(x, u + 1);
        if u + 1 < x.starts(e + 1) {
            assert(x.is_of(u + 1, e));
        } else {
            if f <= e {
                lemma_total_grows(x.tiles_of(), f + 1, e + 1);
            }
            lemma_total_grows(x.tiles_of(), e + 1, f);
            lemma_none_between(x, e + 1, f);
            assert(0 * x.m == 0);
        }
    } else {
        lemma_none_between(x, e + 1, x.k);
    }
}

/// **What stands in a tile are its expert's choices.**
pub(crate) proof fn lemma_in_its_tile(x: Keys, o: Seq<int>, g: int, n: int)
    requires
        x.right() && in_order_of_keys(x, o) && 0 <= g && 0 <= n < tile_size(x, g),
    ensures
        0 <= tile_begin(x, g) + n < x.n,
        (x.key)(o[tile_begin(x, g) + n]) == tile_expert(x, g) < x.k,
{
    let (p, e) = (tile_begin(x, g) + n, x.expert_of(g));
    lemma_tile_fits(x, g);
    lemma_tile_end(x, g);
    lemma_its_places(x, g);
    if g + 1 < x.starts(e + 1) {
        assert(x.is_of(g + 1, e));
        lemma_total_within(x, e);
        lemma_one_expert(x, g + 1);
        lemma_its_places(x, g + 1);
    }
    assert(x.begins(e) <= p < x.begins(e + 1));
    lemma_stand_in_front(x, o, e, p);
    lemma_stand_in_front(x, o, e + 1, p);
}

/// The tiles of an expert are among all.
proof fn lemma_total_within(x: Keys, e: int)
    requires
        x.right() && 0 <= e < x.k,
    ensures
        x.starts(e + 1) <= x.last(),
        x.begins(e + 1) == x.begins(e) + x.names_of()(e),
{
    assert forall|d: int| 0 <= d < x.k implies 0 <= #[trigger] x.tiles_of()(d) by {
        lemma_tiles_hold(x, d);
    }
    lemma_total_grows(x.tiles_of(), e + 1, x.k);
}

// ---------------------------------------------------------------- The sum over all tiles
/// What the places from `begin` on add, of which place `p` adds `f(p)`.
pub(crate) open spec fn from_place(f: spec_fn(int) -> real, begin: int) -> spec_fn(int) -> real {
    |n: int| f(begin + n)
}

/// And those of tile `g`.
pub(crate) open spec fn of_tile(x: Keys, f: spec_fn(int) -> real) -> spec_fn(int) -> real {
    |g: int| sum_range(from_place(f, tile_begin(x, g)), 0, tile_size(x, g))
}

/// The tiles before `u` have the places before its first one.
proof fn lemma_tiles_before(x: Keys, f: spec_fn(int) -> real, u: int)
    requires
        x.right() && 0 <= u <= x.last(),
    ensures
        sum_range(of_tile(x, f), 0, u) == sum_range(
            f,
            0,
            if u < x.last() {
                tile_begin(x, u)
            } else {
                x.begins(x.k)
            },
        ),
    decreases u,
{
    let tiles = of_tile(x, f);
    if u == 0 {
        lemma_sum_range_empty(tiles, 0, 0);
        if 0 < x.last() {
            lemma_behind(x, 0);
        } else {
            lemma_none_between(x, 0, x.k);
        }
        lemma_sum_range_empty(f, 0, 0);
    } else {
        let (b, s) = (tile_begin(x, u - 1), tile_size(x, u - 1));
        lemma_tiles_before(x, f, u - 1);
        lemma_behind(x, u - 1);
        lemma_tile_fits(x, u - 1);
        lemma_sum_range_last(tiles, 0, u);
        lemma_sum_range_shift(f, from_place(f, b), b, 0, s);
        lemma_sum_range_split(f, 0, b, b + s);
    }
}

/// What the chip's own choices add: those with an expert's key.
pub(crate) open spec fn of_own(x: Keys, f: spec_fn(int) -> real) -> spec_fn(int) -> real {
    |q: int|
        if (x.key)(q) < x.k {
            f(q)
        } else {
            0real
        }
}

/// **The sum over the places of all tiles is that over the choices of the chip's experts**, of
/// which choice `q` adds `f(q)`.
pub(crate) proof fn lemma_all_tiles(x: Keys, o: Seq<int>, f: spec_fn(int) -> real, many: int)
    requires
        x.right() && in_order_of_keys(x, o) && x.last() <= many,
    ensures
        sum_range(of_tile(x, by_order(o, f)), 0, many) == sum_range(of_own(x, f), 0, x.n),
{
    reveal(is_order);
    let (at, own) = (by_order(o, f), of_own(x, f));
    let (tiles, moved) = (of_tile(x, at), by_order(o, own));
    lemma_last_is_in(x);
    lemma_all_counted(x, x.k);
    lemma_count_grows(x.below(x.k), 0, x.n);
    let end = x.begins(x.k);
    // The tiles behind the last one with places add nothing.
    lemma_sum_range_split(tiles, 0, x.last(), many);
    assert forall|g: int| x.last() <= g < many implies #[trigger] tiles(g) == 0real by {
        lemma_sum_range_empty(from_place(at, tile_begin(x, g)), 0, tile_size(x, g));
    }
    lemma_sum_range_zero(tiles, x.last(), many);
    lemma_tiles_before(x, at, x.last());
    // Nor do the choices of nobody, which stand behind all others.
    lemma_sum_range_split(moved, 0, end, x.n);
    assert forall|p: int| 0 <= p < x.n implies #[trigger] moved(p) == if p < end {
        at(p)
    } else {
        0real
    } by {
        lemma_stand_in_front(x, o, x.k, p);
    }
    lemma_sum_range_ext(at, moved, 0, end);
    lemma_sum_range_zero(moved, end, x.n);
    assert(is_order(o, x.n as nat)) by {
        reveal(in_order_of_keys);
    }
    lemma_reordered(o, x.n as nat, own);
}

} // verus!
