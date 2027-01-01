//! **The calls of `emit::experts::tiles`, and that the list they make is in order**
//! (`list_in_order`), on each chip where every row's experts are integers, dead rows' too. Which
//! integers they are is all one, and no address is made of them but through this list.
//!
//! The chain: a key for each choice, the place of its expert among the chip's own or their number
//! for one that is not here (`gives_keys`); the choices by rising key, each in one place
//! (`gives_rows`); how many choices and tiles each expert has (`lemma_counts`), and those before it
//! (`lemma_before`); among whose tiles each tile is (`lemma_whose`); and the numbers that the tile
//! has (`lemma_laid`). What the numbers mean is counted in [`super::tile_list`], what one operation
//! gives in [`super::int_tables`].
#[cfg(verus_keep_ghost)]
use super::{int_tables::*, tile_list::*};
#[cfg(verus_keep_ghost)]
use crate::emit::experts::tiles::TileSizes;
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Ty, UnaryOperation};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    fronts::lines::*,
    indices::{lemma_split_row, lemma_two},
    part_rows::all_from_part,
    places_by_counts::{lemma_sum_in_front, total},
    places_of_truths::{count, lemma_count_grows},
    rows::cell,
    sorting::{lemma_puts_in_order, order_of},
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::one_each_token;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_nonnegative};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What goes in, and what is said
/// All choices of a step.
pub(crate) open spec fn choices(s: TileSizes) -> int {
    s.rows * s.chosen
}

/// The tiles of the list.
pub(crate) open spec fn listed(s: TileSizes) -> int {
    choices(s) / (s.tile as int) + s.count + 1
}

/// The list's sizes, as `tiles` asks them.
pub(crate) open spec fn sizes_fit(s: TileSizes) -> bool {
    &&& 0 < s.count < past_i32() && 0 < s.tile < past_i32()
    &&& listed(s) < past_i32() && choices(s) + s.tile < past_i32()
    &&& s.moved + s.count < past_i32()
}

/// And as `in_order` asks them.
pub(crate) open spec fn sizes_hold(s: TileSizes) -> bool {
    sizes_fit(s) && 0 < choices(s) && 0 < s.chosen && s.first < 0x4000_0000
}

/// **Every row's experts are integers**, the dead rows' too, whatever integers they are.
#[verifier::opaque]
pub(crate) open spec fn ids_are_whole(ids: HloValue, c: int, s: TileSizes) -> bool {
    forall|i: int, j: int|
        0 <= i < s.rows && 0 <= j < s.chosen ==> (#[trigger] cell(ids, c, i, j)) is Int && fits(
            cell(ids, c, i, j)->Int_0,
        )
}

/// The expert of choice `q`, counted from the chip's first one.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn own_expert(ids: HloValue, c: int, s: TileSizes, q: int) -> int {
    cell(ids, c, q / (s.chosen as int), q % (s.chosen as int))->Int_0 - s.first - c * s.count
}

/// The choices have such keys.
#[verifier::opaque]
pub(crate) open spec fn has_keys(key: HloValue, c: int, s: TileSizes) -> bool {
    forall|p: int|
        0 <= p < choices(s) ==> (#[trigger] entry(key, c, p)) is Int && 0 <= entry(key, c, p)->Int_0
            <= s.count
}

/// They, for the counting.
pub(crate) open spec fn keys_of(key: HloValue, c: int, s: TileSizes) -> Keys {
    Keys {
        key: |p: int| entry(key, c, p)->Int_0,
        n: choices(s),
        k: s.count as int,
        m: s.tile as int,
    }
}

/// The key of each choice is the place of its expert among the chip's, or their number.
#[verifier::opaque]
pub(crate) open spec fn keys_are_experts(
    key: HloValue,
    ids: HloValue,
    c: int,
    s: TileSizes,
) -> bool {
    forall|p: int|
        0 <= p < choices(s) ==> (#[trigger] entry(key, c, p)) == HloNum::Int(
            if 0 <= own_expert(ids, c, s, p) < s.count {
                own_expert(ids, c, s, p)
            } else {
                s.count as int
            },
        )
}

/// `key` has the choices' keys where the experts are known.
#[verifier::opaque]
pub(crate) open spec fn gives_keys(
    key: HloMeaning,
    ids: HloMeaning,
    s: TileSizes,
    chips: int,
) -> bool {
    forall|w: RunStart, c: int|
        w.chips == chips && 0 <= c < chips && #[trigger] ids_are_whole(ids(w), c, s) ==> has_keys(
            key(w),
            c,
            s,
        ) && keys_are_experts(key(w), ids(w), c, s)
}

/// Each place names a row of the step.
#[verifier::opaque]
pub(crate) open spec fn has_rows(order: HloValue, c: int, s: TileSizes) -> bool {
    forall|p: int|
        0 <= p < choices(s) ==> (#[trigger] entry(order, c, p)) is Int && 0 <= entry(
            order,
            c,
            p,
        )->Int_0 < s.rows
}

/// It does on every chip of every run, whatever the keys are.
#[verifier::opaque]
pub(crate) open spec fn gives_rows(order: HloMeaning, s: TileSizes) -> bool {
    forall|w: RunStart, c: int| is_own(w.own) ==> #[trigger] has_rows(order(w), c, s)
}

/// What the list may name.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn room_of(s: TileSizes) -> ListRoom {
    ListRoom {
        rows: s.rows as int,
        places: s.rows * s.chosen,
        tiles: s.rows * s.chosen / (s.tile as int) + s.count + 1,
        experts: s.moved + s.count,
        most: s.tile as int,
    }
}

/// **The program's list is in order** on each chip where the experts are integers.
#[verifier::opaque]
pub(crate) open spec fn makes_a_list(
    (order, expert, begin, size): (HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    ids: HloMeaning,
    s: TileSizes,
    chips: int,
) -> bool {
    forall|w: RunStart, c: int|
        w.chips == chips && 0 <= c < chips && is_own(w.own) && #[trigger] ids_are_whole(
            ids(w),
            c,
            s,
        ) ==> list_in_order(
            TileList {
                order: order(w),
                expert: expert(w),
                begin: begin(w),
                size: size(w),
                chip: c,
            },
            room_of(s),
        )
}

// ---------------------------------------------------------------- The keys
/// A line of i32.
pub(crate) open spec fn ints(n: u64) -> Ty {
    short_of(Element::I32, n)
}

/// The calls of `in_order` up to the key, from each choice's expert counted from the chip's first.
pub(crate) open spec fn key_by(own: HloMeaning, all: u64, s: TileSizes) -> HloMeaning {
    let (line, truths) = (ints(all), short_of(Element::Bool, all));
    let place = means::binary(
        BinaryOperation::Subtract,
        own,
        means::constant(Number::Int(s.first as i64), line),
        line,
    );
    let low = means::compare(Order::Lt, place, means::constant(Number::Int(0), line), truths);
    let high = means::compare(
        Order::Ge,
        place,
        means::constant(Number::Int(s.count as i64), line),
        truths,
    );
    put_by(means::binary(BinaryOperation::Or, low, high, truths), s.count as i64, place, line)
}

/// Each choice's expert, and -1 for all below 0.
pub(crate) open spec fn named_by(ids: HloMeaning, all: u64) -> HloMeaning {
    let line = ints(all);
    means::binary(
        BinaryOperation::Maximum,
        means::reshape(ids, line),
        means::constant(Number::Int(-1i64), line),
        line,
    )
}

/// The key of choice `p`.
proof fn lemma_key(
    (ids, own): (HloMeaning, HloMeaning),
    all: u64,
    s: TileSizes,
    chips: int,
    w: RunStart,
    (c, p): (int, int),
)
    requires
        sizes_hold(s) && all == choices(s),
        ids(w).ty.shape == seq![s.rows, s.chosen],
        w.chips == chips && 0 <= c < chips && 0 <= p < all,
        ids_are_whole(ids(w), c, s),
        chips > 1 ==> s.count * chips <= 0x4000_0000,
        if chips > 1 {
            all_from_part(own, named_by(ids, all), s.count as int, chips)
        } else {
            own == named_by(ids, all)
        },
    ensures
        entry(key_by(own, all, s)(w), c, p) == HloNum::Int(
            if 0 <= own_expert(ids(w), c, s, p) < s.count {
                own_expert(ids(w), c, s, p)
            } else {
                s.count as int
            },
        ),
{
    let (line, named, at) = (ints(all), named_by(ids, all), seq![p]);
    lemma_split_row(s.rows, s.chosen, p);
    let (i, j) = (p / (s.chosen as int), p % (s.chosen as int));
    lemma_two(s.rows, s.chosen, i, j);
    assert(flat(seq![all], at) == p) by {
        reveal_with_fuel(flat, 2);
    }
    reveal(ids_are_whole);
    let id = cell(ids(w), c, i, j)->Int_0;
    assert(cell(ids(w), c, i, j) is Int);
    lemma_made(-1i64, line, w, c, at);
    lemma_two_ends(id, -1);
    let some = if id >= -1 {
        id
    } else {
        -1
    };
    assert((named(w).at)(c, at) == HloNum::Int(some));
    lemma_mul_nonnegative(c, s.count as int);
    lemma_mul_inequality(c, chips, s.count as int);
    lemma_mul_is_commutative(chips, s.count as int);
    let mine = some - c * s.count;
    assert((own(w).at)(c, at) == HloNum::Int(mine)) by {
        if chips > 1 {
            reveal(all_from_part);
        } else {
            assert(c == 0 && c * s.count == 0);
        }
    }
    let n = mine - s.first;
    lemma_made(s.first as i64, line, w, c, at);
    lemma_made(0, line, w, c, at);
    lemma_made(s.count as i64, line, w, c, at);
    lemma_two_whole(mine, s.first as int);
    lemma_two_truths(n < 0, n >= s.count);
    let truths = short_of(Element::Bool, all);
    let place = means::binary(
        BinaryOperation::Subtract,
        own,
        means::constant(Number::Int(s.first as i64), line),
        line,
    );
    let low = means::compare(Order::Lt, place, means::constant(Number::Int(0), line), truths);
    let high = means::compare(
        Order::Ge,
        place,
        means::constant(Number::Int(s.count as i64), line),
        truths,
    );
    let nobodys = means::binary(BinaryOperation::Or, low, high, truths);
    assert((place(w).at)(c, at) == HloNum::Int(n));
    assert((low(w).at)(c, at) == truth(n < 0) && (high(w).at)(c, at) == truth(n >= s.count)) by {
        reveal(compared);
    }
    assert((nobodys(w).at)(c, at) == truth(n < 0 || n >= s.count));
    lemma_put((nobodys, place), s.count as i64, line, w, (c, at), (n < 0 || n >= s.count, n));
}

/// **Every choice has a key.**
pub(crate) proof fn lemma_gives_keys(
    (ids, own): (HloMeaning, HloMeaning),
    all: u64,
    s: TileSizes,
    chips: int,
)
    requires
        sizes_hold(s) && all == choices(s),
        forall|w: RunStart| (#[trigger] ids(w)).ty.shape == seq![s.rows, s.chosen],
        chips > 1 ==> s.count * chips <= 0x4000_0000,
        if chips > 1 {
            all_from_part(own, named_by(ids, all), s.count as int, chips)
        } else {
            own == named_by(ids, all)
        },
    ensures
        gives_keys(key_by(own, all, s), ids, s, chips),
{
    reveal(gives_keys);
    let key = key_by(own, all, s);
    assert forall|w: RunStart, c: int|
        w.chips == chips && 0 <= c < chips && #[trigger] ids_are_whole(
            ids(w),
            c,
            s,
        ) implies has_keys(key(w), c, s) && keys_are_experts(key(w), ids(w), c, s) by {
        reveal(has_keys);
        reveal(keys_are_experts);
        assert forall|p: int| 0 <= p < choices(s) implies #[trigger] entry(key(w), c, p)
            == HloNum::Int(
            if 0 <= own_expert(ids(w), c, s, p) < s.count {
                own_expert(ids(w), c, s, p)
            } else {
                s.count as int
            },
        ) by {
            lemma_key((ids, own), all, s, chips, w, (c, p));
        }
    }
}

// ---------------------------------------------------------------- The order
/// The row of each choice, before the sort.
pub(crate) open spec fn rows_by(all: u64, s: TileSizes) -> HloMeaning {
    means::reshape(means::iota(0, long_of(Element::I32, s.rows, s.chosen)), ints(all))
}

/// **A sort puts the choices in some order, so each place names a row**, by whatever integers it
/// sorts.
pub(crate) proof fn lemma_gives_rows(at: int, down: HloMeaning, all: u64, s: TileSizes)
    requires
        sizes_hold(s) && all == choices(s),
        forall|w: RunStart| (#[trigger] down(w)).ty == ints(all),
    ensures
        gives_rows(means::sorted(at, down, rows_by(all, s), ints(all)), s),
{
    reveal(is_order);
    let (row, line) = (rows_by(all, s), ints(all));
    let order = means::sorted(at, down, row, line);
    lemma_few_rows(s);
    reveal(gives_rows);
    assert forall|w: RunStart, c: int| is_own(w.own) implies #[trigger] has_rows(
        order(w),
        c,
        s,
    ) by {
        let none = Seq::<int>::empty();
        let o = order_of(w, at, down(w), c, none);
        assert(down(w).ty == line);
        lemma_puts_in_order(w, at, down(w), c, none);
        reveal(has_rows);
        assert forall|p: int| 0 <= p < choices(s) implies (#[trigger] entry(order(w), c, p)) is Int
            && 0 <= entry(order(w), c, p)->Int_0 < s.rows by {
            assert(none.push(p) =~= seq![p]);
            assert(comes_from(w, at, down(w), c, none.push(p)) == Some(o[p]));
            assert(0 <= o[p] < all);
            assert(seq![p].drop_last().push(o[p]) =~= seq![o[p]]);
            assert(entry(order(w), c, p) == entry(row(w), c, o[p])) by {
                reveal(sorted);
            }
            lemma_row_of(all, s, w, (c, o[p]));
        }
    }
}

/// The rows are as few as the choices.
pub(crate) proof fn lemma_few_rows(s: TileSizes)
    requires
        sizes_hold(s),
    ensures
        s.rows < past_i32(),
{
    lemma_mul_inequality(1, s.chosen as int, s.rows as int);
    lemma_mul_is_commutative(s.chosen as int, s.rows as int);
}

/// The row of choice `q`.
pub(crate) proof fn lemma_row_of(all: u64, s: TileSizes, w: RunStart, (c, q): (int, int))
    requires
        sizes_hold(s) && all == choices(s) && s.rows < past_i32() && 0 <= q < all,
    ensures
        entry(rows_by(all, s)(w), c, q) == HloNum::Int(q / (s.chosen as int)),
        0 <= q / (s.chosen as int) < s.rows,
{
    lemma_split_row(s.rows, s.chosen, q);
    let (i, j) = (q / (s.chosen as int), q % (s.chosen as int));
    lemma_two(s.rows, s.chosen, i, j);
    assert(flat(seq![all], seq![q]) == q) by {
        reveal_with_fuel(flat, 2);
    }
    lemma_made(0, long_of(Element::I32, s.rows, s.chosen), w, c, seq![i, j]);
}

// ---------------------------------------------------------------- How many each expert has
/// The calls of `per_expert`: how many choices each has.
pub(crate) open spec fn each_by(key: HloMeaning, all: u64, s: TileSizes) -> HloMeaning {
    let seen = long_of(Element::I32, all, s.count);
    let its = means::compare(
        Order::Eq,
        means::broadcast(seq![0usize], key, seen),
        means::iota(1, seen),
        long_of(Element::Bool, all, s.count),
    );
    sum_where_by((its, means::constant(Number::Int(1), seen)), 0, (all, s.count), s.count)
}

/// And how many tiles they fill.
pub(crate) open spec fn filled_by(each: HloMeaning, s: TileSizes) -> HloMeaning {
    let line = ints(s.count);
    means::binary(
        BinaryOperation::Divide,
        means::binary(
            BinaryOperation::Add,
            each,
            means::constant(Number::Int((s.tile - 1) as i64), line),
            line,
        ),
        means::constant(Number::Int(s.tile as i64), line),
        line,
    )
}

/// The keys are such keys.
pub(crate) proof fn lemma_right(key: HloValue, c: int, s: TileSizes)
    requires
        sizes_hold(s) && has_keys(key, c, s),
    ensures
        keys_of(key, c, s).right(),
{
    reveal(has_keys);
}

/// **They are the counts.**
pub(crate) proof fn lemma_counts(
    (key, each): (HloMeaning, HloMeaning),
    all: u64,
    s: TileSizes,
    w: RunStart,
    (c, e): (int, int),
)
    requires
        sizes_hold(s) && all == choices(s),
        has_keys(key(w), c, s) && 0 <= e < s.count,
        each == each_by(key, all, s),
    ensures
        ({
            let x = keys_of(key(w), c, s);
            &&& entry(each(w), c, e) == HloNum::Int(x.names_of()(e))
            &&& entry(filled_by(each, s)(w), c, e) == HloNum::Int(x.tiles_of()(e))
        }),
{
    let (x, seen, line) = (
        keys_of(key(w), c, s),
        long_of(Element::I32, all, s.count),
        ints(s.count),
    );
    let (p, ones) = (x.of(e), one_each_token());
    let its = means::compare(
        Order::Eq,
        means::broadcast(seq![0usize], key, seen),
        means::iota(1, seen),
        long_of(Element::Bool, all, s.count),
    );
    let one = means::constant(Number::Int(1), seen);
    lemma_right(key(w), c, s);
    lemma_tiles_hold(x, e);
    lemma_all_counted(x, e);
    lemma_all_counted(x, e + 1);
    let own = x.names_of()(e);
    assert(own == count(p, x.n));
    assert(x.begins(e + 1) == x.begins(e) + own);
    lemma_count_grows(x.below(e), 0, x.n);
    assert(0 <= own <= all);
    assert forall|q: int| 0 <= q < all implies #[trigger] cell(its(w), c, q, e) == truth(p(q)) by {
        reveal(has_keys);
        assert(entry(key(w), c, q) == HloNum::Int((x.key)(q)));
        lemma_laid_out(key, seen, w, c, q, e);
        lemma_made(0, seen, w, c, seq![q, e]);
        reveal(compared);
    }
    assert forall|q: int| 0 <= q < all && p(q) implies #[trigger] cell(one(w), c, q, e)
        == HloNum::Int(ones(q)) by {
        lemma_made(1, seen, w, c, seq![q, e]);
    }
    lemma_column_sum((its, one), (all, s.count), w, (c, e), p, ones);
    assert(entry(each(w), c, e) == HloNum::Int(own));
    lemma_made((s.tile - 1) as i64, line, w, c, seq![e]);
    lemma_made(s.tile as i64, line, w, c, seq![e]);
    lemma_two_whole(own, s.tile - 1);
    lemma_two_parts(own + s.tile - 1, s.tile as int);
}

// ---------------------------------------------------------------- Those before each
/// The calls that add up, for each expert, what those before it have.
pub(crate) open spec fn before_by(v: HloMeaning, k: u64) -> HloMeaning {
    let table = long_of(Element::I32, k, k);
    let before = means::compare(
        Order::Lt,
        means::iota(1, table),
        means::iota(0, table),
        long_of(Element::Bool, k, k),
    );
    sum_where_by((before, means::broadcast(seq![1usize], v, table)), 1, (k, k), k)
}

/// **It is the sum of those in front.**
pub(crate) proof fn lemma_before(
    v: HloMeaning,
    k: u64,
    w: RunStart,
    (c, d): (int, int),
    f: spec_fn(int) -> int,
)
    requires
        0 <= d < k < past_i32(),
        forall|e: int| 0 <= e < k ==> #[trigger] entry(v(w), c, e) == HloNum::Int(f(e)),
        forall|e: int| 0 <= e < k ==> 0 <= #[trigger] f(e),
        total(f, k as int) < past_i32(),
    ensures
        entry(before_by(v, k)(w), c, d) == HloNum::Int(total(f, d)),
        0 <= total(f, d) <= total(f, k as int),
{
    let (table, p) = (long_of(Element::I32, k, k), |e: int| e < d);
    let before = means::compare(
        Order::Lt,
        means::iota(1, table),
        means::iota(0, table),
        long_of(Element::Bool, k, k),
    );
    let of = means::broadcast(seq![1usize], v, table);
    lemma_total_grows(f, d, k as int);
    lemma_sum_in_front(p, f, d, k as int);
    assert forall|e: int| 0 <= e < k implies #[trigger] cell(before(w), c, d, e) == truth(p(e)) by {
        lemma_made(0, table, w, c, seq![d, e]);
        reveal(compared);
    }
    assert forall|e: int| 0 <= e < k && p(e) implies #[trigger] cell(of(w), c, d, e) == HloNum::Int(
        f(e),
    ) by {
        lemma_laid_out(v, table, w, c, d, e);
        assert(entry(v(w), c, e) == HloNum::Int(f(e)));
    }
    lemma_row_sum((before, of), (k, k), w, (c, d), p, f);
}

/// The first and the last tile of each expert, and all tiles.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct Counted {
    /// The choices' keys.
    pub key: HloMeaning,
    /// How many choices each expert has.
    pub each: HloMeaning,
    /// How many tiles.
    pub filled: HloMeaning,
    /// The choices of those before it.
    pub begins: HloMeaning,
    /// Their tiles.
    pub starts: HloMeaning,
    /// Where its own tiles end.
    pub ends: HloMeaning,
    /// All tiles that have places.
    pub last: HloMeaning,
}

impl Counted {
    /// They are made so.
    pub(crate) open spec fn made(self, all: u64, s: TileSizes) -> bool {
        let line = ints(s.count);
        &&& self.each == each_by(self.key, all, s) && self.filled == filled_by(self.each, s)
        &&& self.begins == before_by(self.each, s.count)
        &&& self.starts == before_by(self.filled, s.count)
        &&& self.ends == means::binary(BinaryOperation::Add, self.starts, self.filled, line)
        &&& self.last == means::reduce(
            Fold::Add,
            seq![0usize],
            self.filled,
            Ty { element: Element::I32, shape: Seq::empty() },
        )
    }

    /// What they are, by the counting.
    #[verifier::opaque]
    pub(crate) open spec fn hold(self, w: RunStart, c: int, s: TileSizes) -> bool {
        let x = keys_of((self.key)(w), c, s);
        &&& ((self.last)(w).at)(c, Seq::<int>::empty()) == HloNum::Int(x.last())
        &&& 0 <= x.last() < listed(s)
        &&& forall|e: int|
            0 <= e < s.count ==> #[trigger] entry((self.each)(w), c, e) == HloNum::Int(
                x.names_of()(e),
            )
        &&& forall|e: int|
            0 <= e < s.count ==> #[trigger] entry((self.begins)(w), c, e) == HloNum::Int(
                x.begins(e),
            )
        &&& forall|e: int|
            0 <= e < s.count ==> #[trigger] entry((self.starts)(w), c, e) == HloNum::Int(
                x.starts(e),
            ) && 0 <= x.starts(e) <= x.last()
        &&& forall|e: int|
            0 <= e < s.count ==> #[trigger] entry((self.ends)(w), c, e) == HloNum::Int(
                x.starts(e + 1),
            ) && 0 <= x.starts(e + 1) <= x.last()
    }
}

/// **The sums are those of the counting.**
pub(crate) proof fn lemma_counted(v: Counted, all: u64, s: TileSizes, w: RunStart, c: int)
    requires
        sizes_hold(s) && all == choices(s),
        v.made(all, s) && has_keys((v.key)(w), c, s),
    ensures
        v.hold(w, c, s),
{
    let (x, k) = (keys_of((v.key)(w), c, s), s.count);
    lemma_right((v.key)(w), c, s);
    lemma_last_is_in(x);
    lemma_all_counted(x, k as int);
    let (names, tiles) = (x.names_of(), x.tiles_of());
    assert forall|e: int| 0 <= e < k implies #[trigger] entry((v.each)(w), c, e) == HloNum::Int(
        names(e),
    ) by {
        lemma_counts((v.key, v.each), all, s, w, (c, e));
    }
    assert forall|e: int| 0 <= e < k implies #[trigger] entry((v.filled)(w), c, e) == HloNum::Int(
        tiles(e),
    ) by {
        lemma_counts((v.key, v.each), all, s, w, (c, e));
    }
    assert forall|e: int| 0 <= e < k implies 0 <= #[trigger] names(e) by {
        lemma_tiles_hold(x, e);
    }
    assert forall|e: int| 0 <= e < k implies 0 <= #[trigger] tiles(e) by {
        lemma_tiles_hold(x, e);
    }
    assert(total(names, k as int) == x.begins(k as int) && total(tiles, k as int) == x.last());
    assert forall|e: int| 0 <= e < k implies #[trigger] entry((v.begins)(w), c, e) == HloNum::Int(
        x.begins(e),
    ) by {
        lemma_before(v.each, k, w, (c, e), names);
    }
    assert forall|e: int| 0 <= e < k implies #[trigger] entry((v.starts)(w), c, e) == HloNum::Int(
        x.starts(e),
    ) && 0 <= x.starts(e) <= x.last() by {
        lemma_before(v.filled, k, w, (c, e), tiles);
    }
    assert forall|e: int| 0 <= e < k implies #[trigger] entry((v.ends)(w), c, e) == HloNum::Int(
        x.starts(e + 1),
    ) && 0 <= x.starts(e + 1) <= x.last() by {
        assert(entry((v.starts)(w), c, e) == HloNum::Int(x.starts(e)));
        assert(entry((v.filled)(w), c, e) == HloNum::Int(tiles(e)));
        assert(x.starts(e + 1) == x.starts(e) + tiles(e));
        lemma_total_grows(tiles, e + 1, k as int);
        lemma_two_whole(x.starts(e), tiles(e));
    }
    assert((v.filled)(w).ty.shape == seq![k]);
    lemma_line_total(v.filled, k, w, c, tiles);
    reveal(Counted::hold);
}

// ---------------------------------------------------------------- Whose each tile is
/// Of each tile whether it has places, and the same by experts: which one stands there, where the
/// expert's own begin, and whether it is one of them.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct Whose {
    /// Whether it has places.
    pub there: HloMeaning,
    /// Which tile stands there.
    pub used: HloMeaning,
    /// Where the expert's begin.
    pub from: HloMeaning,
    /// Whether it is the expert's.
    pub own: HloMeaning,
}

/// Which tile stands at each place of the list: itself, or the last one with places.
pub(crate) open spec fn used_by(last: HloMeaning, many: u64) -> HloMeaning {
    let line = ints(many);
    let same = |n: i64| means::constant(Number::Int(n), line);
    let (number, end) = (means::iota(0, line), means::broadcast(Seq::empty(), last, line));
    let least = means::binary(
        BinaryOperation::Maximum,
        means::binary(BinaryOperation::Subtract, end, same(1), line),
        same(0),
        line,
    );
    means::binary(BinaryOperation::Minimum, number, least, line)
}

/// Whether the tile there has places.
pub(crate) open spec fn there_by(last: HloMeaning, many: u64) -> HloMeaning {
    let line = ints(many);
    means::compare(
        Order::Lt,
        means::iota(0, line),
        means::broadcast(Seq::empty(), last, line),
        short_of(Element::Bool, many),
    )
}

impl Whose {
    /// They are made so, for a list of `many`.
    pub(crate) open spec fn made(self, v: Counted, many: u64, k: u64) -> bool {
        let (wide, truths) = (long_of(Element::I32, many, k), long_of(Element::Bool, many, k));
        &&& self.there == there_by(v.last, many)
        &&& self.used == means::broadcast(seq![0usize], used_by(v.last, many), wide)
        &&& self.from == means::broadcast(seq![1usize], v.starts, wide)
        &&& self.own == means::binary(
            BinaryOperation::And,
            means::compare(Order::Ge, self.used, self.from, truths),
            means::compare(
                Order::Lt,
                self.used,
                means::broadcast(seq![1usize], v.ends, wide),
                truths,
            ),
            truths,
        )
    }

    /// What they are at tile `g`.
    #[verifier::opaque]
    pub(crate) open spec fn hold(self, x: Keys, w: RunStart, (c, g): (int, int)) -> bool {
        let u = x.used(g);
        &&& entry((self.there)(w), c, g) == truth(g < x.last())
        &&& 0 <= u < past_i32()
        &&& forall|e: int|
            0 <= e < x.k ==> #[trigger] cell((self.used)(w), c, g, e) == HloNum::Int(u)
        &&& forall|e: int|
            0 <= e < x.k ==> #[trigger] cell((self.from)(w), c, g, e) == HloNum::Int(x.starts(e))
                && 0 <= x.starts(e) < past_i32()
        &&& forall|e: int|
            0 <= e < x.k ==> #[trigger] cell((self.own)(w), c, g, e) == truth(x.is_of(u, e))
    }
}

/// **A tile is the expert's among whose tiles it is.**
pub(crate) proof fn lemma_whose(
    (v, z): (Counted, Whose),
    (many, s): (u64, TileSizes),
    w: RunStart,
    (c, g): (int, int),
)
    requires
        sizes_hold(s) && many == listed(s) && 0 <= g < many,
        z.made(v, many, s.count) && v.hold(w, c, s),
    ensures
        z.hold(keys_of((v.key)(w), c, s), w, (c, g)),
{
    let (x, k) = (keys_of((v.key)(w), c, s), s.count);
    let (line, wide, at) = (ints(many), long_of(Element::I32, many, k), seq![g]);
    let (truths, last, u) = (long_of(Element::Bool, many, k), x.last(), x.used(g));
    let same = |n: i64| means::constant(Number::Int(n), line);
    let (number, end) = (means::iota(0, line), means::broadcast(Seq::empty(), v.last, line));
    let less = means::binary(BinaryOperation::Subtract, end, same(1), line);
    let least = means::binary(BinaryOperation::Maximum, less, same(0), line);
    let one = means::binary(BinaryOperation::Minimum, number, least, line);
    reveal(Counted::hold);
    reveal(compared);
    lemma_made(0, line, w, c, at);
    lemma_made(1, line, w, c, at);
    lemma_laid_out(v.last, line, w, c, g, 0);
    assert(entry(number(w), c, g) == HloNum::Int(g) && entry(end(w), c, g) == HloNum::Int(last));
    lemma_two_whole(last, 1);
    assert(entry(less(w), c, g) == HloNum::Int(last - 1));
    lemma_two_ends(last - 1, 0);
    let low = if last - 1 >= 0 {
        last - 1
    } else {
        0
    };
    assert(entry(least(w), c, g) == HloNum::Int(low));
    lemma_two_ends(g, low);
    assert(entry(one(w), c, g) == HloNum::Int(u));
    let to = means::broadcast(seq![1usize], v.ends, wide);
    let (past, short) = (
        means::compare(Order::Ge, z.used, z.from, truths),
        means::compare(Order::Lt, z.used, to, truths),
    );
    assert forall|e: int| 0 <= e < k implies #[trigger] cell((z.used)(w), c, g, e) == HloNum::Int(
        u,
    ) by {
        lemma_laid_out(one, wide, w, c, g, e);
    }
    assert forall|e: int| 0 <= e < k implies #[trigger] cell((z.from)(w), c, g, e) == HloNum::Int(
        x.starts(e),
    ) && 0 <= x.starts(e) < past_i32() by {
        lemma_laid_out(v.starts, wide, w, c, g, e);
        assert(entry((v.starts)(w), c, e) == HloNum::Int(x.starts(e)));
    }
    assert forall|e: int| 0 <= e < k implies #[trigger] cell((z.own)(w), c, g, e) == truth(
        x.is_of(u, e),
    ) by {
        lemma_laid_out(v.ends, wide, w, c, g, e);
        assert(entry((v.ends)(w), c, e) == HloNum::Int(x.starts(e + 1)));
        assert(cell((z.used)(w), c, g, e) == HloNum::Int(u));
        assert(cell((z.from)(w), c, g, e) == HloNum::Int(x.starts(e)));
        assert(cell(past(w), c, g, e) == truth(u >= x.starts(e)));
        assert(cell(short(w), c, g, e) == truth(u < x.starts(e + 1)));
        lemma_two_truths(u >= x.starts(e), u < x.starts(e + 1));
    }
    reveal(Whose::hold);
}

// ---------------------------------------------------------------- What stands at each tile
/// How many of its expert's choices stand before each tile, by experts.
pub(crate) open spec fn which_by(z: Whose, many: u64, s: TileSizes) -> HloMeaning {
    let wide = long_of(Element::I32, many, s.count);
    means::binary(
        BinaryOperation::Multiply,
        means::binary(BinaryOperation::Subtract, z.used, z.from, wide),
        means::constant(Number::Int(s.tile as i64), wide),
        wide,
    )
}

/// A line of the experts' along the columns of a table with a row for each tile.
pub(crate) open spec fn across(x: HloMeaning, many: u64, k: u64) -> HloMeaning {
    means::broadcast(seq![1usize], x, long_of(Element::I32, many, k))
}

/// Each tile's expert.
pub(crate) open spec fn expert_by(z: Whose, many: u64, s: TileSizes) -> HloMeaning {
    let (line, wide) = (ints(many), long_of(Element::I32, many, s.count));
    means::binary(
        BinaryOperation::Add,
        sum_where_by((z.own, means::iota(1, wide)), 1, (many, s.count), many),
        means::constant(Number::Int(s.moved as i64), line),
        line,
    )
}

/// Its first place.
pub(crate) open spec fn begin_by(v: Counted, z: Whose, many: u64, s: TileSizes) -> HloMeaning {
    let wide = long_of(Element::I32, many, s.count);
    let at = means::binary(
        BinaryOperation::Add,
        across(v.begins, many, s.count),
        which_by(z, many, s),
        wide,
    );
    sum_where_by((z.own, at), 1, (many, s.count), many)
}

/// How many places it has.
pub(crate) open spec fn size_by(v: Counted, z: Whose, many: u64, s: TileSizes) -> HloMeaning {
    let (line, wide) = (ints(many), long_of(Element::I32, many, s.count));
    let left = means::binary(
        BinaryOperation::Subtract,
        across(v.each, many, s.count),
        which_by(z, many, s),
        wide,
    );
    put_by(
        means::unary(UnaryOperation::Not, z.there, short_of(Element::Bool, many)),
        0,
        means::binary(
            BinaryOperation::Minimum,
            sum_where_by((z.own, left), 1, (many, s.count), many),
            means::constant(Number::Int(s.tile as i64), line),
            line,
        ),
        line,
    )
}

/// The calls of `laid`: the numbers of the tiles.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub(crate) ghost struct Laid {
    /// How many of its expert's choices stand before the tile, by experts.
    pub which: HloMeaning,
    /// Its expert.
    pub expert: HloMeaning,
    /// Its first place.
    pub begin: HloMeaning,
    /// How many it has.
    pub size: HloMeaning,
}

impl Laid {
    /// They are made so.
    pub(crate) open spec fn made(self, v: Counted, z: Whose, many: u64, s: TileSizes) -> bool {
        &&& self.which == which_by(z, many, s) && self.expert == expert_by(z, many, s)
        &&& self.begin == begin_by(v, z, many, s) && self.size == size_by(v, z, many, s)
    }
}

/// The sum over a tile's experts of numbers of its own one alone: that one's, or 0 where it is
/// nobody's.
proof fn lemma_own_sum(
    (own, n): (HloMeaning, HloMeaning),
    (many, k): (u64, u64),
    w: RunStart,
    (c, g): (int, int),
    (x, f): (Keys, spec_fn(int) -> int),
)
    requires
        x.right() && x.k == k && 0 <= g,
        forall|e: int|
            0 <= e < k ==> #[trigger] cell(own(w), c, g, e) == truth(x.is_of(x.used(g), e)),
        0 < x.last() ==> {
            let o = x.expert_of(x.used(g));
            cell(n(w), c, g, o) == HloNum::Int(f(o)) && 0 <= f(o) < past_i32()
        },
    ensures
        entry(sum_where_by((own, n), 1, (many, k), many)(w), c, g) == HloNum::Int(
            if 0 < x.last() {
                f(x.expert_of(x.used(g)))
            } else {
                0
            },
        ),
{
    let u = x.used(g);
    let o = if 0 < x.last() {
        x.expert_of(u)
    } else {
        -1
    };
    let (p, only) = (
        |e: int| x.is_of(u, e),
        |e: int|
            if e == o {
                f(e)
            } else {
                0
            },
    );
    if 0 < x.last() {
        lemma_one_expert(x, u);
    }
    assert forall|e: int| 0 <= e < k implies (#[trigger] p(e) ==> e == o) by {
        if 0 < x.last() {
            assert(x.is_of(u, e) <==> e == o);
        } else {
            lemma_no_tiles(x, e + 1);
        }
    }
    if 0 <= o < k {
        assert(x.is_of(u, o));
    }
    lemma_just_one(p, only, k as int, o);
    lemma_row_sum((own, n), (many, k), w, (c, g), p, only);
}

/// Where no tile has places none begins behind the first.
proof fn lemma_no_tiles(x: Keys, e: int)
    requires
        x.right() && x.last() <= 0 && 0 <= e <= x.k,
    ensures
        x.starts(e) == 0,
{
    assert forall|d: int| 0 <= d < x.k implies 0 <= #[trigger] x.tiles_of()(d) by {
        lemma_tiles_hold(x, d);
    }
    lemma_total_grows(x.tiles_of(), e, x.k);
}

/// How many of the expert's choices stand before the tile, where the tile is its own.
proof fn lemma_which(
    (v, z, l): (Counted, Whose, Laid),
    (many, s): (u64, TileSizes),
    w: RunStart,
    (c, g): (int, int),
)
    requires
        sizes_hold(s) && 0 <= g < many && l.made(v, z, many, s),
        has_keys((v.key)(w), c, s),
        0 < keys_of((v.key)(w), c, s).last(),
        z.hold(keys_of((v.key)(w), c, s), w, (c, g)),
    ensures
        ({
            let x = keys_of((v.key)(w), c, s);
            let (u, o) = (x.used(g), x.expert_of(x.used(g)));
            &&& x.right() && 0 <= o < s.count
            &&& cell((l.which)(w), c, g, o) == HloNum::Int(x.before(u, o))
            &&& 0 <= x.begins(o) && 0 <= x.before(u, o) < x.names_of()(o)
            &&& x.begins(o) + x.names_of()(o) <= x.n
        }),
{
    let x = keys_of((v.key)(w), c, s);
    let (u, o) = (x.used(g), x.expert_of(x.used(g)));
    let wide = long_of(Element::I32, many, s.count);
    lemma_right((v.key)(w), c, s);
    lemma_one_expert(x, u);
    lemma_its_places(x, u);
    reveal(Whose::hold);
    let d = means::binary(BinaryOperation::Subtract, z.used, z.from, wide);
    assert(cell((z.used)(w), c, g, o) == HloNum::Int(u));
    assert(cell((z.from)(w), c, g, o) == HloNum::Int(x.starts(o)));
    lemma_two_whole(u, x.starts(o));
    assert(cell(d(w), c, g, o) == HloNum::Int(u - x.starts(o)));
    lemma_made(s.tile as i64, wide, w, c, seq![g, o]);
    lemma_two_whole(u - x.starts(o), s.tile as int);
}

/// A number cut to what a tile holds, and 0 where the tile has no places.
proof fn lemma_cut_to_a_tile(
    (there, left): (HloMeaning, HloMeaning),
    (many, tile): (u64, u64),
    w: RunStart,
    (c, g): (int, int),
    (n, p): (int, bool),
)
    requires
        fits(tile as int) && entry(there(w), c, g) == truth(p) && entry(left(w), c, g)
            == HloNum::Int(n),
    ensures
        ({
            let line = ints(many);
            let some = means::binary(
                BinaryOperation::Minimum,
                left,
                means::constant(Number::Int(tile as i64), line),
                line,
            );
            let none = means::unary(UnaryOperation::Not, there, short_of(Element::Bool, many));
            entry(put_by(none, 0, some, line)(w), c, g) == HloNum::Int(
                if !p {
                    0
                } else if n <= tile {
                    n
                } else {
                    tile as int
                },
            )
        }),
{
    let (line, least) = (
        ints(many),
        if n <= tile {
            n
        } else {
            tile as int
        },
    );
    let some = means::binary(
        BinaryOperation::Minimum,
        left,
        means::constant(Number::Int(tile as i64), line),
        line,
    );
    let none = means::unary(UnaryOperation::Not, there, short_of(Element::Bool, many));
    lemma_made(tile as i64, line, w, c, seq![g]);
    lemma_two_ends(n, tile as int);
    assert(entry(some(w), c, g) == HloNum::Int(least));
    lemma_two_truths(p, p);
    assert((none(w).at)(c, seq![g]) == truth(!p));
    lemma_put((none, some), 0, line, w, (c, seq![g]), (!p, least));
}

/// **What stands at tile `g` is what the counting says.**
pub(crate) proof fn lemma_laid(
    (v, z, l): (Counted, Whose, Laid),
    (many, s): (u64, TileSizes),
    w: RunStart,
    (c, g): (int, int),
)
    requires
        sizes_hold(s) && many == listed(s) && 0 <= g < many && l.made(v, z, many, s),
        has_keys((v.key)(w), c, s) && v.hold(w, c, s),
        z.hold(keys_of((v.key)(w), c, s), w, (c, g)),
    ensures
        ({
            let x = keys_of((v.key)(w), c, s);
            &&& entry((l.expert)(w), c, g) == HloNum::Int(tile_expert(x, g) + s.moved)
            &&& entry((l.begin)(w), c, g) == HloNum::Int(tile_begin(x, g))
            &&& entry((l.size)(w), c, g) == HloNum::Int(tile_size(x, g))
        }),
{
    let x = keys_of((v.key)(w), c, s);
    let (u, o) = (x.used(g), x.expert_of(x.used(g)));
    let (line, wide, k) = (ints(many), long_of(Element::I32, many, s.count), (many, s.count));
    let (numbers, at, left) = (
        means::iota(1, wide),
        means::binary(BinaryOperation::Add, across(v.begins, many, s.count), l.which, wide),
        means::binary(BinaryOperation::Subtract, across(v.each, many, s.count), l.which, wide),
    );
    let (f_expert, f_begin, f_left) = (
        |e: int| e,
        |e: int| x.begins(e) + x.before(u, e),
        |e: int| x.names_of()(e) - x.before(u, e),
    );
    lemma_right((v.key)(w), c, s);
    assert(forall|e: int|
        0 <= e < s.count ==> #[trigger] cell((z.own)(w), c, g, e) == truth(x.is_of(u, e))) by {
        reveal(Whose::hold);
    }
    if 0 < x.last() {
        lemma_which((v, z, l), (many, s), w, (c, g));
        lemma_made(0, wide, w, c, seq![g, o]);
        lemma_laid_out(v.begins, wide, w, c, g, o);
        lemma_laid_out(v.each, wide, w, c, g, o);
        assert(entry((v.begins)(w), c, o) == HloNum::Int(x.begins(o)) && entry((v.each)(w), c, o)
            == HloNum::Int(x.names_of()(o))) by {
            reveal(Counted::hold);
        }
        lemma_two_whole(x.begins(o), x.before(u, o));
        lemma_two_whole(x.names_of()(o), x.before(u, o));
        assert(cell(numbers(w), c, g, o) == HloNum::Int(f_expert(o)));
        assert(cell(at(w), c, g, o) == HloNum::Int(f_begin(o)));
        assert(cell(left(w), c, g, o) == HloNum::Int(f_left(o)));
    }
    lemma_own_sum((z.own, numbers), k, w, (c, g), (x, f_expert));
    lemma_own_sum((z.own, at), k, w, (c, g), (x, f_begin));
    lemma_own_sum((z.own, left), k, w, (c, g), (x, f_left));
    lemma_tile_fits(x, g);
    lemma_made(s.moved as i64, line, w, c, seq![g]);
    lemma_two_whole(tile_expert(x, g), s.moved as int);
    let (sum, there) = (sum_where_by((z.own, left), 1, k, many), g < x.last());
    assert(entry((z.there)(w), c, g) == truth(there)) by {
        reveal(Whose::hold);
    }
    lemma_cut_to_a_tile((z.there, sum), (many, s.tile), w, (c, g), (tile_left(x, g), there));
}

// ---------------------------------------------------------------- The list
/// **The list is in order**, on each chip where the experts are integers.
pub(crate) proof fn lemma_makes_a_list(
    (v, z, l): (Counted, Whose, Laid),
    (order, ids): (HloMeaning, HloMeaning),
    (all, many): (u64, u64),
    s: TileSizes,
    chips: int,
)
    requires
        sizes_hold(s) && all == choices(s) && many == listed(s),
        gives_keys(v.key, ids, s, chips) && gives_rows(order, s),
        v.made(all, s) && z.made(v, many, s.count) && l.made(v, z, many, s),
    ensures
        makes_a_list((order, l.expert, l.begin, l.size), ids, s, chips),
{
    reveal(makes_a_list);
    assert forall|w: RunStart, c: int|
        w.chips == chips && 0 <= c < chips && is_own(w.own) && #[trigger] ids_are_whole(
            ids(w),
            c,
            s,
        ) implies list_in_order(
        TileList {
            order: order(w),
            expert: (l.expert)(w),
            begin: (l.begin)(w),
            size: (l.size)(w),
            chip: c,
        },
        room_of(s),
    ) by {
        let x = keys_of((v.key)(w), c, s);
        let t = TileList {
            order: order(w),
            expert: (l.expert)(w),
            begin: (l.begin)(w),
            size: (l.size)(w),
            chip: c,
        };
        assert(has_keys((v.key)(w), c, s)) by {
            reveal(gives_keys);
        }
        lemma_right((v.key)(w), c, s);
        lemma_counted(v, all, s, w, c);
        lemma_last_is_in(x);
        assert forall|g: int| 0 <= g < many implies #[trigger] tile_fits(t, room_of(s), g)
            && places_of(t, g) == tile_size(x, g) by {
            lemma_whose((v, z), (many, s), w, (c, g));
            lemma_laid((v, z, l), (many, s), w, (c, g));
            lemma_tile_fits(x, g);
        }
        assert forall|g: int, h: int| 0 <= g < h < many && 0 < #[trigger] places_of(t, h) implies 0
            < #[trigger] places_of(t, g) by {
            assert(tile_fits(t, room_of(s), g) && tile_fits(t, room_of(s), h));
            lemma_tile_fits(x, g);
            lemma_tile_fits(x, h);
        }
        assert(tile_fits(t, room_of(s), many - 1));
        assert(has_rows(order(w), c, s)) by {
            reveal(gives_rows);
        }
        reveal(has_rows);
        reveal(list_in_order);
    }
}

} // verus!
