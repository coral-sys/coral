//! **The list of tiles has the chip's choices, each once, with its own row and share, in a tile of
//! its own expert** (`has_the_choices`): the second promise of `emit::experts::tiles`, beside
//! that the list is in order ([`super::tile_calls`]).
//!
//! It is said of sums, since that is what the kernel gives: whatever a place adds, made of its row,
//! its tile's expert and its share, the sum over the places of all tiles is the sum over the step's
//! choices whose expert is the chip's. So no choice is left out, none is counted twice, and no
//! share or row stands beside another's expert: a function could tell.
#[cfg(verus_keep_ghost)]
use super::{int_tables::*, tile_calls::*, tile_list::*, tile_sums::*};
#[cfg(verus_keep_ghost)]
use crate::emit::experts::tiles::TileSizes;
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
use crate::meaning::num::HloNum;
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    fronts::lines::*,
    indices::{lemma_split_row, lemma_two},
    rows::cell,
    sorting::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::sum::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
    lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is said
/// What a place, or a choice, adds: made of its row, its expert and its share.
pub type Addend = spec_fn(int, int, HloNum) -> real;

/// What each place of tile `g` adds on a chip: by the row that it names, the tile's expert and its
/// share.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn place_adds(t: TileList, share: HloValue, f: Addend, g: int) -> spec_fn(
    int,
) -> real {
    |n: int|
        {
            let p = entry(t.begin, t.chip, g)->Int_0 + n;
            f(
                entry(t.order, t.chip, p)->Int_0,
                entry(t.expert, t.chip, g)->Int_0,
                entry(share, t.chip, p),
            )
        }
}

/// What each tile adds.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn tile_adds(t: TileList, share: HloValue, f: Addend) -> spec_fn(int) -> real {
    |g: int| sum_range(place_adds(t, share, f, g), 0, places_of(t, g))
}

/// What the places of all `many` tiles add.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn sum_of_places(t: TileList, share: HloValue, f: Addend, many: int) -> real {
    sum_range(tile_adds(t, share, f), 0, many)
}

/// What each of the step's choices adds, if its expert is one of the chip's: by its row, the place
/// of its expert in the kernel's arrays and its share.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn own_adds(
    (ids, shares): (HloValue, HloValue),
    c: int,
    s: TileSizes,
    f: Addend,
) -> spec_fn(int) -> real {
    |q: int|
        {
            let (i, j) = (q / (s.chosen as int), q % (s.chosen as int));
            let e = own_expert(ids, c, s, q);
            if 0 <= e < s.count {
                f(i, e + s.moved, cell(shares, c, i, j))
            } else {
                0real
            }
        }
}

/// What all of them add.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn sum_of_choices(
    given: (HloValue, HloValue),
    c: int,
    s: TileSizes,
    f: Addend,
) -> real {
    sum_range(own_adds(given, c, s, f), 0, s.rows * s.chosen)
}

/// Place `n` of tile `g` has choice `q`: its row, its share, and its expert is the tile's.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn is_choice_there(
    (t, share): (TileList, HloValue),
    (ids, shares): (HloValue, HloValue),
    s: TileSizes,
    (g, n, q): (int, int, int),
) -> bool {
    let (i, j) = (q / (s.chosen as int), q % (s.chosen as int));
    let (p, e) = (entry(t.begin, t.chip, g)->Int_0 + n, own_expert(ids, t.chip, s, q));
    &&& 0 <= q < s.rows * s.chosen && 0 <= e < s.count
    &&& entry(t.order, t.chip, p) == HloNum::Int(i) && entry(t.expert, t.chip, g) == HloNum::Int(
        e + s.moved,
    )
    &&& entry(share, t.chip, p) == cell(shares, t.chip, i, j)
}

/// It has some.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn has_one_there(
    list: (TileList, HloValue),
    given: (HloValue, HloValue),
    s: TileSizes,
    (g, n): (int, int),
) -> bool {
    exists|q: int| #[trigger] is_choice_there(list, given, s, (g, n, q))
}

/// **Each place of a tile has one of the chip's choices.** That none is there twice and none left
/// out is the other half ([`has_the_choices`]).
#[verifier::opaque]
pub open spec fn places_have_choices(
    t: TileList,
    share: HloValue,
    given: (HloValue, HloValue),
    s: TileSizes,
) -> bool {
    forall|g: int, n: int|
        0 <= g < room_of(s).tiles && 0 <= n < places_of(t, g) ==> #[trigger] has_one_there(
            (t, share),
            given,
            s,
            (g, n),
        )
}

/// **The list has the chip's choices, each once, with its row, its expert and its share.**
#[verifier::opaque]
pub open spec fn has_the_choices(
    t: TileList,
    share: HloValue,
    (ids, shares): (HloValue, HloValue),
    s: TileSizes,
) -> bool {
    forall|f: Addend| #[trigger]
        sum_of_places(t, share, f, room_of(s).tiles) == sum_of_choices((ids, shares), t.chip, s, f)
}

/// **The program's list has them** on each chip where the experts are integers.
#[verifier::opaque]
pub(crate) open spec fn lists_the_choices(
    (order, expert, begin, size): (HloMeaning, HloMeaning, HloMeaning, HloMeaning),
    share: HloMeaning,
    (ids, shares): (HloMeaning, HloMeaning),
    s: TileSizes,
    chips: int,
) -> bool {
    forall|w: RunStart, c: int|
        w.chips == chips && 0 <= c < chips && w.exact && is_own(w.own) && #[trigger] ids_are_whole(
            ids(w),
            c,
            s,
        ) ==> {
            let t = TileList {
                order: order(w),
                expert: expert(w),
                begin: begin(w),
                size: size(w),
                chip: c,
            };
            &&& has_the_choices(t, share(w), (ids(w), shares(w)), s)
            &&& places_have_choices(t, share(w), (ids(w), shares(w)), s)
        }
}

// ---------------------------------------------------------------- The sort
/// What the sort goes by: the largest first is the least expert first, and of one expert the least
/// row.
pub(crate) open spec fn down_by(
    (key, row): (HloMeaning, HloMeaning),
    all: u64,
    span: u64,
    top: u64,
) -> HloMeaning {
    let line = ints(all);
    let same = |n: i64| means::constant(Number::Int(n), line);
    means::binary(
        BinaryOperation::Subtract,
        same((top - 1) as i64),
        means::binary(
            BinaryOperation::Add,
            means::binary(BinaryOperation::Multiply, key, same(span as i64), line),
            row,
            line,
        ),
        line,
    )
}

/// Its element: a known integer.
proof fn lemma_down_at(
    key: HloMeaning,
    (all, span, top): (u64, u64, u64),
    s: TileSizes,
    w: RunStart,
    (c, p): (int, int),
)
    requires
        sizes_hold(s) && all == choices(s) && 0 <= p < all,
        s.rows <= span && top == (s.count + 1) * span && top < past_i32(),
        has_keys(key(w), c, s),
    ensures
        ({
            let k = entry(key(w), c, p)->Int_0;
            entry(down_by((key, rows_by(all, s)), all, span, top)(w), c, p) == HloNum::Int(
                top - 1 - (k * span + p / (s.chosen as int)),
            )
        }),
{
    let (line, at, row) = (ints(all), seq![p], rows_by(all, s));
    let (k, i) = (entry(key(w), c, p)->Int_0, p / (s.chosen as int));
    assert(entry(key(w), c, p) is Int && 0 <= k <= s.count) by {
        reveal(has_keys);
    }
    lemma_few_rows(s);
    lemma_row_of(all, s, w, (c, p));
    lemma_mul_inequality(k, s.count as int, span as int);
    lemma_mul_nonnegative(k, span as int);
    lemma_mul_is_distributive_add_other_way(span as int, s.count as int, 1);
    lemma_made(span as i64, line, w, c, at);
    lemma_made((top - 1) as i64, line, w, c, at);
    lemma_two_whole(k, span as int);
    lemma_two_whole(k * span, i);
    lemma_two_whole(top - 1, k * span + i);
    let same = |n: i64| means::constant(Number::Int(n), line);
    let wide = means::binary(BinaryOperation::Multiply, key, same(span as i64), line);
    let both = means::binary(BinaryOperation::Add, wide, row, line);
    assert(entry(wide(w), c, p) == HloNum::Int(k * span));
    assert(entry(both(w), c, p) == HloNum::Int(k * span + i));
}

/// Of two known integers the one that comes first in a sort is not less.
proof fn lemma_known_ahead(ks: Seq<HloNum>, n: spec_fn(int) -> int)
    requires
        forall|p: int| 0 <= p < ks.len() ==> #[trigger] ks[p] == HloNum::Int(n(p)),
    ensures
        comparable(ks),
        forall|a: int, b: int|
            0 <= a < ks.len() && 0 <= b < ks.len() && #[trigger] ahead(ks, a, b) ==> n(a) >= n(b),
{
    reveal(comparable);
    reveal(compared_keys);
    reveal(compared);
}

/// A number made of an expert and a row below `span` tells the expert.
proof fn lemma_by_expert(a: int, i: int, b: int, j: int, span: int)
    requires
        0 <= i < span && 0 <= j < span && a * span + i <= b * span + j,
    ensures
        a <= b,
{
    if a > b {
        lemma_mul_inequality(b + 1, a, span);
        lemma_mul_is_distributive_add_other_way(span, b, 1);
    }
}

/// **The sort puts the choices by rising key**, whatever their keys are.
pub(crate) proof fn lemma_by_keys(
    at: int,
    key: HloMeaning,
    (all, span, top): (u64, u64, u64),
    s: TileSizes,
    w: RunStart,
    c: int,
)
    requires
        sizes_hold(s) && all == choices(s),
        s.rows <= span && top == (s.count + 1) * span && top < past_i32(),
        has_keys(key(w), c, s) && is_own(w.own),
    ensures
        in_order_of_keys(
            keys_of(key(w), c, s),
            order_of(
                w,
                at,
                down_by((key, rows_by(all, s)), all, span, top)(w),
                c,
                Seq::<int>::empty(),
            ),
        ),
{
    reveal(is_order);
    let (none, x) = (Seq::<int>::empty(), keys_of(key(w), c, s));
    let down = down_by((key, rows_by(all, s)), all, span, top)(w);
    let (ks, o) = (line(down, c, none.push(0)), order_of(w, at, down, c, none));
    let n = |p: int| top - 1 - ((x.key)(p) * span + p / (s.chosen as int));
    lemma_few_rows(s);
    lemma_puts_in_order(w, at, down, c, none);
    assert(ks.len() == all);
    assert forall|p: int| 0 <= p < ks.len() implies #[trigger] ks[p] == HloNum::Int(n(p)) by {
        lemma_down_at(key, (all, span, top), s, w, (c, p));
        assert(none.push(0).drop_last().push(p) =~= seq![p]);
        assert(ks[p] == entry(down, c, p));
    }
    lemma_known_ahead(ks, n);
    lemma_comparable(ks);
    lemma_sorting(ks);
    assert(o == sorting(ks));
    assert forall|a: int, b: int| 0 <= a <= b < x.n implies (x.key)(#[trigger] o[a]) <= (x.key)(
        #[trigger] o[b],
    ) by {
        if a < b {
            assert(ahead(ks, sorting(ks)[a], sorting(ks)[b]));
            assert(0 <= o[a] < all && 0 <= o[b] < all);
            lemma_row_of(all, s, w, (c, o[a]));
            lemma_row_of(all, s, w, (c, o[b]));
            lemma_by_expert(
                (x.key)(o[a]),
                o[a] / (s.chosen as int),
                (x.key)(o[b]),
                o[b] / (s.chosen as int),
                span as int,
            );
        }
    }
    reveal(in_order_of_keys);
}

/// What the sort moves: at place `p` stands what stood at `o[p]`.
proof fn lemma_moved(
    at: int,
    (down, x): (HloMeaning, HloMeaning),
    to: Ty,
    all: u64,
    w: RunStart,
    (c, p): (int, int),
)
    requires
        is_own(w.own) && down(w).ty == ints(all) && 0 <= p < all,
        w.exact || to.element is I32,
    ensures
        ({
            let o = order_of(w, at, down(w), c, Seq::<int>::empty());
            &&& 0 <= o[p] < all
            &&& entry(means::sorted(at, down, x, to)(w), c, p) == entry(x(w), c, o[p])
        }),
{
    reveal(is_order);
    let none = Seq::<int>::empty();
    let o = order_of(w, at, down(w), c, none);
    lemma_puts_in_order(w, at, down(w), c, none);
    assert(none.push(p) =~= seq![p]);
    assert(comes_from(w, at, down(w), c, none.push(p)) == Some(o[p]));
    assert(seq![p].drop_last().push(o[p]) =~= seq![o[p]]);
    reveal(sorted);
}

/// Place `p` has the row and the share of choice `q`.
pub(crate) open spec fn has_choice(
    (order, share): (HloValue, HloValue),
    shares: HloValue,
    s: TileSizes,
    (c, p, q): (int, int, int),
) -> bool {
    let (i, j) = (q / (s.chosen as int), q % (s.chosen as int));
    entry(order, c, p) == HloNum::Int(i) && entry(share, c, p) == cell(shares, c, i, j)
}

/// The places have the choices in order `o`, by rising key.
#[verifier::opaque]
pub(crate) open spec fn has_order_of_choices(
    (key, order, share): (HloValue, HloValue, HloValue),
    shares: HloValue,
    s: TileSizes,
    c: int,
    o: Seq<int>,
) -> bool {
    &&& in_order_of_keys(keys_of(key, c, s), o)
    &&& forall|p: int|
        0 <= p < choices(s) ==> #[trigger] has_choice((order, share), shares, s, (c, p, o[p]))
}

/// They have them in some such order.
pub(crate) open spec fn in_some_order(
    key: HloValue,
    order: HloValue,
    share: HloValue,
    shares: HloValue,
    s: TileSizes,
    c: int,
) -> bool {
    exists|o: Seq<int>| #[trigger] has_order_of_choices((key, order, share), shares, s, c, o)
}

/// So it is where one is known.
proof fn lemma_in_some_order(
    (key, order, share): (HloValue, HloValue, HloValue),
    shares: HloValue,
    (s, c): (TileSizes, int),
    o: Seq<int>,
)
    requires
        has_order_of_choices((key, order, share), shares, s, c, o),
    ensures
        in_some_order(key, order, share, shares, s, c),
{
}

/// That order.
proof fn lemma_some_order(
    (key, order, share): (HloValue, HloValue, HloValue),
    shares: HloValue,
    (s, c): (TileSizes, int),
) -> (o: Seq<int>)
    requires
        in_some_order(key, order, share, shares, s, c),
    ensures
        has_order_of_choices((key, order, share), shares, s, c, o),
{
    choose|o: Seq<int>| #[trigger] has_order_of_choices((key, order, share), shares, s, c, o)
}

/// It is so on each chip that has the keys.
#[verifier::opaque]
pub(crate) open spec fn stands_by_keys(
    key: HloMeaning,
    order: HloMeaning,
    share: HloMeaning,
    shares: HloMeaning,
    s: TileSizes,
) -> bool {
    forall|w: RunStart, c: int|
        w.exact && is_own(w.own) && #[trigger] has_keys(key(w), c, s) ==> in_some_order(
            key(w),
            order(w),
            share(w),
            shares(w),
            s,
            c,
        )
}

/// The same of what a function gives together.
pub(crate) open spec fn puts_by_keys(
    (key, order, share): (HloMeaning, HloMeaning, HloMeaning),
    shares: HloMeaning,
    s: TileSizes,
) -> bool {
    stands_by_keys(key, order, share, shares, s)
}

/// The shares in a line.
pub(crate) open spec fn shares_by(shares: HloMeaning, e: Element, all: u64) -> HloMeaning {
    means::reshape(shares, short_of(e, all))
}

/// Element `q` of the line.
proof fn lemma_share_of(
    (shares, e): (HloMeaning, Element),
    all: u64,
    s: TileSizes,
    w: RunStart,
    (c, q): (int, int),
)
    requires
        sizes_hold(s) && all == choices(s) && 0 <= q < all && w.exact,
        shares(w).ty.shape == seq![s.rows, s.chosen],
    ensures
        entry(shares_by(shares, e, all)(w), c, q) == cell(
            shares(w),
            c,
            q / (s.chosen as int),
            q % (s.chosen as int),
        ),
{
    lemma_split_row(s.rows, s.chosen, q);
    lemma_two(s.rows, s.chosen, q / (s.chosen as int), q % (s.chosen as int));
    assert(flat(seq![all], seq![q]) == q) by {
        reveal_with_fuel(flat, 2);
    }
}

/// **The sort puts them so**: row and share go with their choice.
pub(crate) proof fn lemma_puts_by_keys(
    at: int,
    (key, shares, e): (HloMeaning, HloMeaning, Element),
    (all, span, top): (u64, u64, u64),
    s: TileSizes,
)
    requires
        sizes_hold(s) && all == choices(s),
        s.rows <= span && top == (s.count + 1) * span && top < past_i32(),
        forall|w: RunStart| (#[trigger] shares(w)).ty.shape == seq![s.rows, s.chosen],
    ensures
        ({
            let (row, line) = (rows_by(all, s), ints(all));
            let down = down_by((key, row), all, span, top);
            let order = means::sorted(at, down, row, line);
            let share = means::sorted(at, down, shares_by(shares, e, all), short_of(e, all));
            puts_by_keys((key, order, share), shares, s)
        }),
{
    lemma_few_rows(s);
    let (row, line) = (rows_by(all, s), ints(all));
    let (flat, to) = (shares_by(shares, e, all), short_of(e, all));
    let down = down_by((key, row), all, span, top);
    let (order, share) = (means::sorted(at, down, row, line), means::sorted(at, down, flat, to));
    assert forall|w: RunStart, c: int|
        w.exact && is_own(w.own) && #[trigger] has_keys(key(w), c, s) implies in_some_order(
        key(w),
        order(w),
        share(w),
        shares(w),
        s,
        c,
    ) by {
        let o = order_of(w, at, down(w), c, Seq::<int>::empty());
        lemma_by_keys(at, key, (all, span, top), s, w, c);
        assert forall|p: int| 0 <= p < choices(s) implies #[trigger] has_choice(
            (order(w), share(w)),
            shares(w),
            s,
            (c, p, o[p]),
        ) by {
            lemma_moved(at, (down, row), line, all, w, (c, p));
            lemma_moved(at, (down, flat), to, all, w, (c, p));
            lemma_row_of(all, s, w, (c, o[p]));
            lemma_share_of((shares, e), all, s, w, (c, o[p]));
        }
        assert(has_order_of_choices((key(w), order(w), share(w)), shares(w), s, c, o)) by {
            reveal(has_order_of_choices);
        }
        lemma_in_some_order((key(w), order(w), share(w)), shares(w), (s, c), o);
    }
    reveal(stands_by_keys);
}

// ---------------------------------------------------------------- The sums
/// What choice `q` adds.
pub(crate) open spec fn choice_adds(
    x: Keys,
    shares: HloValue,
    (s, c): (TileSizes, int),
    f: Addend,
) -> spec_fn(int) -> real {
    |q: int|
        f(
            q / (s.chosen as int),
            (x.key)(q) + s.moved,
            cell(shares, c, q / (s.chosen as int), q % (s.chosen as int)),
        )
}

/// Tile `g` stands as the counting says.
pub(crate) open spec fn stands(t: TileList, x: Keys, s: TileSizes, g: int) -> bool {
    &&& entry(t.expert, t.chip, g) == HloNum::Int(tile_expert(x, g) + s.moved)
    &&& entry(t.begin, t.chip, g) == HloNum::Int(tile_begin(x, g))
    &&& entry(t.size, t.chip, g) == HloNum::Int(tile_size(x, g))
}

/// **The places of a tile add what the choices there do.**
proof fn lemma_tile_adds(
    (t, share): (TileList, HloValue),
    (key, shares): (HloValue, HloValue),
    (s, g): (TileSizes, int),
    o: Seq<int>,
    f: Addend,
)
    requires
        sizes_hold(s) && 0 <= g && has_keys(key, t.chip, s),
        stands(t, keys_of(key, t.chip, s), s, g),
        has_order_of_choices((key, t.order, share), shares, s, t.chip, o),
    ensures
        ({
            let x = keys_of(key, t.chip, s);
            let adds = choice_adds(x, shares, (s, t.chip), f);
            tile_adds(t, share, f)(g) == of_tile(x, by_order(o, adds))(g)
        }),
{
    let (x, c) = (keys_of(key, t.chip, s), t.chip);
    let at = by_order(o, choice_adds(x, shares, (s, c), f));
    let (begin, places) = (tile_begin(x, g), place_adds(t, share, f, g));
    lemma_right(key, c, s);
    reveal(has_order_of_choices);
    assert forall|n: int| 0 <= n < tile_size(x, g) implies #[trigger] places(n) == from_place(
        at,
        begin,
    )(n) by {
        lemma_in_its_tile(x, o, g, n);
        let p = begin + n;
        assert(has_choice((t.order, share), shares, s, (c, p, o[p])));
    }
    lemma_sum_range_ext(places, from_place(at, begin), 0, tile_size(x, g));
}

/// **So do all tiles.**
pub(crate) proof fn lemma_has_the_choices(
    (t, share): (TileList, HloValue),
    (key, ids, shares): (HloValue, HloValue, HloValue),
    s: TileSizes,
    o: Seq<int>,
)
    requires
        sizes_hold(s) && has_keys(key, t.chip, s) && keys_are_experts(key, ids, t.chip, s),
        forall|g: int| 0 <= g < listed(s) ==> #[trigger] stands(t, keys_of(key, t.chip, s), s, g),
        has_order_of_choices((key, t.order, share), shares, s, t.chip, o),
    ensures
        has_the_choices(t, share, (ids, shares), s),
{
    let (x, c, many) = (keys_of(key, t.chip, s), t.chip, listed(s));
    lemma_right(key, c, s);
    lemma_last_is_in(x);
    reveal(has_the_choices);
    assert forall|f: Addend| #[trigger]
        sum_of_places(t, share, f, room_of(s).tiles) == sum_of_choices((ids, shares), c, s, f) by {
        let adds = choice_adds(x, shares, (s, c), f);
        let (places, tiles) = (tile_adds(t, share, f), of_tile(x, by_order(o, adds)));
        assert forall|g: int| 0 <= g < many implies #[trigger] places(g) == tiles(g) by {
            assert(stands(t, x, s, g));
            lemma_tile_adds((t, share), (key, shares), (s, g), o, f);
        }
        lemma_sum_range_ext(places, tiles, 0, many);
        assert(in_order_of_keys(x, o)) by {
            reveal(has_order_of_choices);
        }
        lemma_all_tiles(x, o, adds, many);
        let (one, other) = (of_own(x, adds), own_adds((ids, shares), c, s, f));
        assert forall|q: int| 0 <= q < x.n implies #[trigger] one(q) == other(q) by {
            reveal(keys_are_experts);
            assert(entry(key, c, q) == HloNum::Int((x.key)(q)));
        }
        lemma_sum_range_ext(one, other, 0, x.n);
    }
}

/// A place that has a choice has some.
proof fn lemma_has_one_there(
    list: (TileList, HloValue),
    given: (HloValue, HloValue),
    s: TileSizes,
    at: (int, int),
    q: int,
)
    requires
        is_choice_there(list, given, s, (at.0, at.1, q)),
    ensures
        has_one_there(list, given, s, at),
{
}

/// Place `n` of tile `g` has the choice that the order puts there.
proof fn lemma_place_has_choice(
    (t, share): (TileList, HloValue),
    (key, ids, shares): (HloValue, HloValue, HloValue),
    s: TileSizes,
    o: Seq<int>,
    (g, n): (int, int),
)
    requires
        sizes_hold(s) && has_keys(key, t.chip, s) && keys_are_experts(key, ids, t.chip, s),
        stands(t, keys_of(key, t.chip, s), s, g),
        has_order_of_choices((key, t.order, share), shares, s, t.chip, o),
        0 <= g && 0 <= n < places_of(t, g),
    ensures
        has_one_there((t, share), (ids, shares), s, (g, n)),
{
    reveal(is_order);
    let (x, c) = (keys_of(key, t.chip, s), t.chip);
    lemma_right(key, c, s);
    assert(in_order_of_keys(x, o)) by {
        reveal(has_order_of_choices);
    }
    lemma_in_its_tile(x, o, g, n);
    let p = tile_begin(x, g) + n;
    let q = o[p];
    assert(has_choice((t.order, share), shares, s, (c, p, q))) by {
        reveal(has_order_of_choices);
    }
    assert(0 <= q < choices(s)) by {
        reveal(in_order_of_keys);
    }
    assert(0 <= own_expert(ids, c, s, q) < s.count && own_expert(ids, c, s, q) == (x.key)(q)) by {
        reveal(keys_are_experts);
        assert(entry(key, c, q) is Int);
    }
    lemma_has_one_there((t, share), (ids, shares), s, (g, n), q);
}

/// **And each place has one of the choices.**
proof fn lemma_places_have_choices(
    (t, share): (TileList, HloValue),
    (key, ids, shares): (HloValue, HloValue, HloValue),
    s: TileSizes,
    o: Seq<int>,
)
    requires
        sizes_hold(s) && has_keys(key, t.chip, s) && keys_are_experts(key, ids, t.chip, s),
        forall|g: int| 0 <= g < listed(s) ==> #[trigger] stands(t, keys_of(key, t.chip, s), s, g),
        has_order_of_choices((key, t.order, share), shares, s, t.chip, o),
    ensures
        places_have_choices(t, share, (ids, shares), s),
{
    assert forall|g: int, n: int|
        0 <= g < room_of(s).tiles && 0 <= n < places_of(t, g) implies #[trigger] has_one_there(
        (t, share),
        (ids, shares),
        s,
        (g, n),
    ) by {
        assert(stands(t, keys_of(key, t.chip, s), s, g));
        lemma_place_has_choice((t, share), (key, ids, shares), s, o, (g, n));
    }
    reveal(places_have_choices);
}

/// **The program's list has the chip's choices.**
pub(crate) proof fn lemma_lists_the_choices(
    (v, z, l): (Counted, Whose, Laid),
    (order, share): (HloMeaning, HloMeaning),
    (ids, shares): (HloMeaning, HloMeaning),
    (all, many): (u64, u64),
    s: TileSizes,
    chips: int,
)
    requires
        sizes_hold(s) && all == choices(s) && many == listed(s),
        gives_keys(v.key, ids, s, chips) && puts_by_keys((v.key, order, share), shares, s),
        v.made(all, s) && z.made(v, many, s.count) && l.made(v, z, many, s),
    ensures
        lists_the_choices((order, l.expert, l.begin, l.size), share, (ids, shares), s, chips),
{
    reveal(lists_the_choices);
    assert forall|w: RunStart, c: int|
        w.chips == chips && 0 <= c < chips && w.exact && is_own(w.own) && #[trigger] ids_are_whole(
            ids(w),
            c,
            s,
        ) implies {
        let t = TileList {
            order: order(w),
            expert: (l.expert)(w),
            begin: (l.begin)(w),
            size: (l.size)(w),
            chip: c,
        };
        &&& has_the_choices(t, share(w), (ids(w), shares(w)), s)
        &&& places_have_choices(t, share(w), (ids(w), shares(w)), s)
    } by {
        let x = keys_of((v.key)(w), c, s);
        let t = TileList {
            order: order(w),
            expert: (l.expert)(w),
            begin: (l.begin)(w),
            size: (l.size)(w),
            chip: c,
        };
        assert(has_keys((v.key)(w), c, s) && keys_are_experts((v.key)(w), ids(w), c, s)) by {
            reveal(gives_keys);
        }
        lemma_counted(v, all, s, w, c);
        assert forall|g: int| 0 <= g < many implies #[trigger] stands(t, x, s, g) by {
            lemma_whose((v, z), (many, s), w, (c, g));
            lemma_laid((v, z, l), (many, s), w, (c, g));
        }
        let key = v.key;
        assert(in_some_order(key(w), order(w), share(w), shares(w), s, c)) by {
            reveal(stands_by_keys);
        }
        let o = lemma_some_order((key(w), order(w), share(w)), shares(w), (s, c));
        lemma_has_the_choices((t, share(w)), ((v.key)(w), ids(w), shares(w)), s, o);
        lemma_places_have_choices((t, share(w)), ((v.key)(w), ids(w), shares(w)), s, o);
    }
}

} // verus!
