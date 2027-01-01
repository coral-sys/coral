//! **The list of tiles of V4's experts, in order** (`list_in_order`): the words of a statement, and
//! the counting that it rests on. The pinned kernel walks over this list and makes addresses of
//! its numbers, and nobody tests them: no table of a launch has the list, the program makes it.
//!
//! What the kernel rests on, clause by clause (`kernels/fp4/chosen.py`, the text that the digests
//! of `calls::served` are of):
//! - it reads the rows of the places from `begin` to `begin + size`: they lie in the list, and
//!   each names a row of the step;
//! - its room is for so many places a tile;
//! - it loads the weights of the tile's expert, and of the one behind the last full tile: each tile
//!   names an expert of the arrays, also one without places;
//! - it runs as many tiles as have places, from the first on: those stand in front;
//! - and looks up the one behind them: the last tile of the list has none.
//!
//! **The counting.** `n` choices have a key each, the place of their expert among the chip's `k`,
//! or `k` for one that is nobody's. Expert `e` has as many choices as have its key (`names_of`) and
//! fills so many tiles of `m` (`tiles_of`), the last one perhaps not whole. Tile `g` is of the
//! expert among whose tiles it is (`expert_of`). Behind the last tile stands that one's expert
//! again, with no place. All of it is of whole numbers, and nothing of a program is in this file.
#[cfg(verus_keep_ghost)]
use crate::meaning::num::HloNum;
use crate::meaning::ops::HloValue;
#[cfg(verus_keep_ghost)]
use crate::proofs::{places_by_counts::*, places_of_truths::*};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{lemma_div_pos_is_pos, lemma_fundamental_div_mod},
    mul::{
        lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add,
        lemma_mul_is_distributive_sub,
    },
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// The list as a chip has it, in i32: of each place the row that it names; of each tile its
/// expert, its first place and how many it has.
pub ghost struct TileList {
    /// The rows of the places.
    pub order: HloValue,
    /// The experts of the tiles.
    pub expert: HloValue,
    /// Their first places.
    pub begin: HloValue,
    /// How many places they have.
    pub size: HloValue,
    /// The chip.
    pub chip: int,
}

/// What it may name.
pub ghost struct ListRoom {
    /// The rows of the step.
    pub rows: int,
    /// The places of the list.
    pub places: int,
    /// Its tiles.
    pub tiles: int,
    /// The experts of the kernel's arrays.
    pub experts: int,
    /// How many places a tile has at the most.
    pub most: int,
}

/// Element `n` of a table, on a chip.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn entry(table: HloValue, chip: int, n: int) -> HloNum {
    (table.at)(chip, seq![n])
}

/// Tile `g` names an expert of the arrays, lies in the list and has no more places than fit.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn tile_fits(l: TileList, z: ListRoom, g: int) -> bool {
    let (expert, begin, size) = (
        entry(l.expert, l.chip, g),
        entry(l.begin, l.chip, g),
        entry(l.size, l.chip, g),
    );
    &&& expert is Int && begin is Int && size is Int
    &&& 0 <= expert->Int_0 < z.experts && 0 <= size->Int_0 <= z.most
    &&& 0 <= begin->Int_0 && begin->Int_0 + size->Int_0 <= z.places
}

/// How many places tile `g` has.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn places_of(l: TileList, g: int) -> int {
    entry(l.size, l.chip, g)->Int_0
}

/// **The list is in order**: each tile fits; those with places stand before those without, and the
/// last one has none; and each place names a row of the step.
#[verifier::opaque]
pub open spec fn list_in_order(l: TileList, z: ListRoom) -> bool {
    &&& 0 < z.tiles && places_of(l, z.tiles - 1) == 0
    &&& forall|g: int| 0 <= g < z.tiles ==> #[trigger] tile_fits(l, z, g)
    &&& forall|g: int, h: int|
        0 <= g < h < z.tiles && 0 < #[trigger] places_of(l, h) ==> 0 < #[trigger] places_of(l, g)
    &&& forall|p: int|
        0 <= p < z.places ==> (#[trigger] entry(l.order, l.chip, p)) is Int && 0 <= entry(
            l.order,
            l.chip,
            p,
        )->Int_0 < z.rows
}

// ---------------------------------------------------------------- The counting
/// The keys of `n` choices, each that of one of `k` experts or `k` itself, and tiles of `m`.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct Keys {
    /// The key of each choice.
    pub key: spec_fn(int) -> int,
    /// How many choices.
    pub n: int,
    /// How many experts.
    pub k: int,
    /// How many choices a tile holds.
    pub m: int,
}

impl Keys {
    /// They are such keys.
    pub(crate) open spec fn right(self) -> bool {
        &&& 0 <= self.n && 1 <= self.k && 1 <= self.m
        &&& forall|p: int| 0 <= p < self.n ==> 0 <= #[trigger] (self.key)(p) <= self.k
    }

    /// The choices of expert `e`.
    pub(crate) open spec fn of(self, e: int) -> spec_fn(int) -> bool {
        |p: int| (self.key)(p) == e
    }

    /// Those of the experts before it.
    pub(crate) open spec fn below(self, e: int) -> spec_fn(int) -> bool {
        |p: int| (self.key)(p) < e
    }

    /// How many choices each expert has.
    pub(crate) open spec fn names_of(self) -> spec_fn(int) -> int {
        |e: int| count(self.of(e), self.n)
    }

    /// And how many tiles they fill.
    pub(crate) open spec fn tiles_of(self) -> spec_fn(int) -> int {
        |e: int| (count(self.of(e), self.n) + self.m - 1) / self.m
    }

    /// The choices of the experts before `e`: where its own begin.
    pub(crate) open spec fn begins(self, e: int) -> int {
        total(self.names_of(), e)
    }

    /// Their tiles: the number of its first one.
    pub(crate) open spec fn starts(self, e: int) -> int {
        total(self.tiles_of(), e)
    }

    /// All tiles that have places.
    pub(crate) open spec fn last(self) -> int {
        self.starts(self.k)
    }

    /// The tile that stands at `g`: itself, or the last one that has places, or 0 if none has.
    pub(crate) open spec fn used(self, g: int) -> int {
        let least = if self.last() - 1 >= 0 {
            self.last() - 1
        } else {
            0
        };
        if g <= least {
            g
        } else {
            least
        }
    }

    /// The expert among whose tiles tile `u` is.
    pub(crate) open spec fn expert_of(self, u: int) -> int {
        count(|e: int| self.starts(e + 1) <= u, self.k)
    }

    /// Tile `u` is one of expert `e`'s.
    pub(crate) open spec fn is_of(self, u: int, e: int) -> bool {
        self.starts(e) <= u && u < self.starts(e + 1)
    }

    /// How many of its expert's choices stand before tile `u`.
    pub(crate) open spec fn before(self, u: int, e: int) -> int {
        (u - self.starts(e)) * self.m
    }
}

/// What is a sum of numbers of at least 0 grows.
pub(crate) proof fn lemma_total_grows(f: spec_fn(int) -> int, a: int, b: int)
    requires
        0 <= a <= b,
        forall|e: int| 0 <= e < b ==> 0 <= #[trigger] f(e),
    ensures
        0 <= total(f, a) <= total(f, b),
    decreases b,
{
    if a < b {
        assert(0 <= f(b - 1));
        lemma_total_grows(f, a, b - 1);
    } else if 0 < a {
        assert(0 <= f(a - 1));
        lemma_total_grows(f, a - 1, a - 1);
    }
}

/// Of two kinds of which none is both, all together are as many as the one and the other.
proof fn lemma_two_kinds(
    both: spec_fn(int) -> bool,
    one: spec_fn(int) -> bool,
    other: spec_fn(int) -> bool,
    n: int,
)
    requires
        0 <= n,
        forall|p: int|
            0 <= p < n ==> #[trigger] both(p) == (one(p) || other(p)) && !(one(p) && other(p)),
    ensures
        count(both, n) == count(one, n) + count(other, n),
    decreases n,
{
    if 0 < n {
        lemma_two_kinds(both, one, other, n - 1);
        assert(both(n - 1) == (one(n - 1) || other(n - 1)));
    }
}

/// The choices of the first `e` experts are those with a key below `e`.
pub(crate) proof fn lemma_all_counted(x: Keys, e: int)
    requires
        x.right() && 0 <= e,
    ensures
        x.begins(e) == count(x.below(e), x.n),
        x.begins(e) <= x.n,
    decreases e,
{
    let below = x.below(e);
    if 0 < e {
        let (less, own) = (x.below(e - 1), x.of(e - 1));
        lemma_all_counted(x, e - 1);
        lemma_two_kinds(below, less, own, x.n);
        assert(x.names_of()(e - 1) == count(own, x.n));
    } else {
        lemma_few(below, 0, x.n);
        assert(count(below, 0) == 0);
    }
    lemma_count_grows(below, 0, x.n);
}

/// So many tiles hold an expert's choices, and one fewer does not.
pub(crate) proof fn lemma_tiles_hold(x: Keys, e: int)
    requires
        x.right(),
    ensures
        0 <= x.names_of()(e) && 0 <= x.tiles_of()(e),
        x.names_of()(e) <= x.m * x.tiles_of()(e) <= x.names_of()(e) + x.m - 1,
{
    let (own, m) = (x.names_of()(e), x.m);
    lemma_count_grows(x.of(e), 0, x.n);
    assert(x.tiles_of()(e) == (own + m - 1) / m);
    lemma_fundamental_div_mod(own + m - 1, m);
    lemma_div_pos_is_pos(own + m - 1, m);
}

/// The tiles of the first `e` experts, in places.
proof fn lemma_room(x: Keys, e: int)
    requires
        x.right() && 0 <= e,
    ensures
        x.m * x.starts(e) <= x.begins(e) + e * (x.m - 1),
    decreases e,
{
    if 0 < e {
        lemma_room(x, e - 1);
        lemma_tiles_hold(x, e - 1);
        lemma_mul_is_distributive_add(x.m, x.starts(e - 1), x.tiles_of()(e - 1));
        lemma_mul_is_distributive_add(x.m - 1, e - 1, 1);
        lemma_mul_is_commutative(x.m - 1, e);
        lemma_mul_is_commutative(x.m - 1, e - 1);
    } else {
        assert(x.starts(0) == 0 && x.begins(0) == 0);
        assert(x.m * 0 == 0 && 0 * (x.m - 1) == 0);
    }
}

/// **A list of `n / m + k` tiles has room for all that have places**, so one more is empty.
pub(crate) proof fn lemma_last_is_in(x: Keys)
    requires
        x.right(),
    ensures
        0 <= x.last() <= x.n / x.m + x.k,
{
    let (last, whole) = (x.last(), x.n / x.m);
    lemma_room(x, x.k);
    lemma_all_counted(x, x.k);
    lemma_fundamental_div_mod(x.n, x.m);
    assert forall|e: int| 0 <= e < x.k implies 0 <= #[trigger] x.tiles_of()(e) by {
        lemma_tiles_hold(x, e);
    }
    lemma_total_grows(x.tiles_of(), 0, x.k);
    if last > whole + x.k {
        lemma_mul_inequality(whole + x.k + 1, last, x.m);
        lemma_mul_is_commutative(x.m, last);
        lemma_mul_is_commutative(x.m, whole + x.k + 1);
        lemma_mul_is_distributive_add(x.m, whole, x.k + 1);
        lemma_mul_is_distributive_add(x.m, x.k, 1);
        lemma_mul_is_distributive_sub(x.k, x.m, 1);
        lemma_mul_is_commutative(x.m, x.k);
    }
}

/// **A tile that has places is of just one expert.**
pub(crate) proof fn lemma_one_expert(x: Keys, u: int)
    requires
        x.right() && 0 <= u < x.last(),
    ensures
        0 <= x.expert_of(u) < x.k,
        forall|e: int| 0 <= e < x.k ==> (#[trigger] x.is_of(u, e) <==> e == x.expert_of(u)),
{
    let h = |e: int| x.starts(e + 1);
    assert forall|e: int| 0 <= e < x.k implies 0 <= #[trigger] x.tiles_of()(e) by {
        lemma_tiles_hold(x, e);
    }
    assert forall|a: int, b: int| 0 <= a <= b < x.k implies #[trigger] h(a) <= #[trigger] h(b) by {
        lemma_total_grows(x.tiles_of(), a + 1, b + 1);
    }
    lemma_in_front(h, u, x.k);
    let own = x.expert_of(u);
    lemma_count_same(|e: int| h(e) <= u, |e: int| x.starts(e + 1) <= u, x.k);
    assert(own < x.k) by {
        if own == x.k {
            assert(h(x.k - 1) <= u);
        }
    }
    assert(u < h(own));
    assert(x.starts(own) <= u) by {
        if 0 < own {
            assert(h(own - 1) <= u);
        }
    }
    assert forall|e: int| 0 <= e < x.k implies (#[trigger] x.is_of(u, e) <==> e == own) by {
        if e < own {
            assert(h(e) <= u);
        } else if own < e {
            lemma_total_grows(x.tiles_of(), own + 1, e);
        }
    }
}

/// **The tile's places are its expert's**: at least one, and they end with that expert's last.
pub(crate) proof fn lemma_its_places(x: Keys, u: int)
    requires
        x.right() && 0 <= u < x.last(),
    ensures
        ({
            let e = x.expert_of(u);
            &&& 0 <= x.begins(e) && 0 <= x.before(u, e) < x.names_of()(e)
            &&& x.begins(e) + x.names_of()(e) <= x.n
        }),
{
    let e = x.expert_of(u);
    lemma_one_expert(x, u);
    assert(x.is_of(u, e));
    let (d, tiles, own) = (u - x.starts(e), x.tiles_of()(e), x.names_of()(e));
    lemma_tiles_hold(x, e);
    assert(x.starts(e + 1) == x.starts(e) + tiles);
    assert(0 <= d <= tiles - 1);
    lemma_mul_inequality(d, tiles - 1, x.m);
    lemma_mul_inequality(0, d, x.m);
    lemma_mul_is_distributive_sub(x.m, tiles, 1);
    lemma_mul_is_commutative(x.m, tiles - 1);
    lemma_all_counted(x, e);
    lemma_all_counted(x, e + 1);
    assert(x.begins(e + 1) == x.begins(e) + own);
    lemma_count_grows(x.below(e), 0, x.n);
}

// ---------------------------------------------------------------- What stands at a tile
/// The expert of tile `g`, without the place of its layer.
pub(crate) open spec fn tile_expert(x: Keys, g: int) -> int {
    if 0 < x.last() {
        x.expert_of(x.used(g))
    } else {
        0
    }
}

/// Its first place.
pub(crate) open spec fn tile_begin(x: Keys, g: int) -> int {
    if 0 < x.last() {
        let (u, e) = (x.used(g), x.expert_of(x.used(g)));
        x.begins(e) + x.before(u, e)
    } else {
        0
    }
}

/// How many of its expert's choices stand from that place on.
pub(crate) open spec fn tile_left(x: Keys, g: int) -> int {
    if 0 < x.last() {
        let (u, e) = (x.used(g), x.expert_of(x.used(g)));
        x.names_of()(e) - x.before(u, e)
    } else {
        0
    }
}

/// How many places it has.
pub(crate) open spec fn tile_size(x: Keys, g: int) -> int {
    if g < x.last() {
        if tile_left(x, g) <= x.m {
            tile_left(x, g)
        } else {
            x.m
        }
    } else {
        0
    }
}

/// **Each of them fits**, and has places just where it is one of the first `last`.
pub(crate) proof fn lemma_tile_fits(x: Keys, g: int)
    requires
        x.right() && 0 <= g,
    ensures
        0 <= tile_expert(x, g) < x.k,
        0 <= tile_begin(x, g) && 0 <= tile_left(x, g) <= x.n && 0 <= tile_size(x, g) <= x.m,
        tile_begin(x, g) + tile_size(x, g) <= x.n,
        0 < tile_size(x, g) <==> g < x.last(),
{
    if 0 < x.last() {
        let u = x.used(g);
        assert(0 <= u < x.last());
        lemma_one_expert(x, u);
        lemma_its_places(x, u);
    }
}

// ---------------------------------------------------------------- An example
/// Five choices, of which three have expert 1, one expert 0 and one nobody, in tiles of two: expert
/// 0 fills one tile and expert 1 two, so tile 2 is expert 1's second and has one place.
proof fn five_choices()
    ensures
        ({
            let key = |p: int|
                if p == 0 {
                    0int
                } else if p == 4 {
                    2int
                } else {
                    1int
                };
            let x = Keys { key, n: 5, k: 2, m: 2 };
            &&& x.right() && x.names_of()(0) == 1 && x.names_of()(1) == 3
            &&& x.tiles_of()(0) == 1 && x.tiles_of()(1) == 2 && x.last() == 3
        }),
{
    let key = |p: int|
        if p == 0 {
            0int
        } else if p == 4 {
            2int
        } else {
            1int
        };
    let x = Keys { key, n: 5, k: 2, m: 2 };
    let (first, second) = (|p: int| key(p) == 0, |p: int| key(p) == 1);
    reveal_with_fuel(coral_op_dense::sample::drawn::sum_among, 6);
    assert(count(first, 5) == 1 && count(second, 5) == 3);
    lemma_count_same(first, x.of(0), 5);
    lemma_count_same(second, x.of(1), 5);
    assert(x.names_of()(0) == 1 && x.names_of()(1) == 3);
    assert(x.tiles_of()(0) == 1 && x.tiles_of()(1) == 2);
    reveal_with_fuel(total, 3);
}

} // verus!
