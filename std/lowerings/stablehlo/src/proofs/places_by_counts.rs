//! **The calls of `emit::listed`, and what each of their numbers is** for a row whose words are
//! there: sums of its truths, over the bits of a page, over the pages, and over the pages that a
//! place of the list has passed. They end at the list of the taken entries (`lemma_listed`).
//!
//! **And that the counting is exact** (`counts_are_exact`). The meaning of a program says of a
//! number that it stays what it is when a float is cast to another, so a sum that a bf16 has not
//! would go unseen here. Therefore it is said by itself: each factor of a product is a whole
//! number from -32 to 32, which a bf16 has, and so is each product. No sum has more than 2^15 of
//! them, so each part of a sum, in whatever order a chip adds, is a whole number below 2^24, which
//! an f32 has.
#[cfg(verus_keep_ghost)]
use crate::builder::sliced_from;
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Fold, Number, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    fronts::{
        count::{lemma_folded_whole, lemma_term},
        lines::*,
        sums::*,
    },
    indices::lemma_two,
    moves::lemma_three,
    places_of_truths::*,
    rows::cell,
    truth_words::*,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::{one_each_token, sum_among};
#[cfg(verus_keep_ghost)]
use vstd::{arithmetic::div_mod::lemma_small_mod, set_lib::set_int_range};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The calls
/// The calls of `numbers`: each element's number along `dim`, as a float.
pub(crate) open spec fn index_by(dim: int, to: Ty) -> HloMeaning {
    means::convert(means::iota(dim, Ty { element: Element::I32, shape: to.shape }), to)
}

/// The calls of `up_to_each`: 1 where the row's number is at most the column's.
pub(crate) open spec fn square_by(n: u64) -> HloMeaning {
    let ints = long_of(Element::I32, n, n);
    let before = means::compare(
        Order::Le,
        means::iota(0, ints),
        means::iota(1, ints),
        long_of(Element::Bool, n, n),
    );
    means::convert(before, long_of(Element::Bf16, n, n))
}

/// The truths of the words, by pages.
pub(crate) open spec fn pages_by(words: HloMeaning, (r, g): (u64, u64)) -> HloMeaning {
    means::reshape(opened_by(words, r, g), deep_of(Element::Bool, r, g, 32))
}

/// They as numbers.
pub(crate) open spec fn ones_by(words: HloMeaning, (r, g): (u64, u64)) -> HloMeaning {
    means::convert(pages_by(words, (r, g)), deep_of(Element::Bf16, r, g, 32))
}

/// For each bit how many of its page are true up to and with it.
pub(crate) open spec fn upto_by(words: HloMeaning, (r, g): (u64, u64)) -> HloMeaning {
    means::dot(
        (Seq::empty(), Seq::empty()),
        (seq![2usize], seq![0usize]),
        ones_by(words, (r, g)),
        square_by(32),
        deep_of(Element::F32, r, g, 32),
    )
}

/// How many each page has.
pub(crate) open spec fn per_by(words: HloMeaning, (r, g): (u64, u64)) -> HloMeaning {
    let last = means::slice(
        sliced_from(3, 2, 31),
        upto_by(words, (r, g)),
        deep_of(Element::F32, r, g, 1),
    );
    means::reshape(last, long_of(Element::F32, r, g))
}

/// They as factors.
pub(crate) open spec fn few_by(words: HloMeaning, (r, g): (u64, u64)) -> HloMeaning {
    means::convert(per_by(words, (r, g)), long_of(Element::Bf16, r, g))
}

/// How many each page has with all before it.
pub(crate) open spec fn behind_by(words: HloMeaning, (r, g): (u64, u64)) -> HloMeaning {
    means::dot(
        (Seq::empty(), Seq::empty()),
        (seq![1usize], seq![0usize]),
        few_by(words, (r, g)),
        square_by(g),
        long_of(Element::F32, r, g),
    )
}

/// 1 at each page that a place has passed.
pub(crate) open spec fn passed_by(words: HloMeaning, (r, g, m): (u64, u64, u64)) -> HloMeaning {
    let every = deep_of(Element::F32, r, m, g);
    let passed = means::compare(
        Order::Le,
        means::broadcast(seq![0usize, 2usize], behind_by(words, (r, g)), every),
        index_by(1, every),
        deep_of(Element::Bool, r, m, g),
    );
    means::convert(passed, deep_of(Element::Bf16, r, m, g))
}

/// What the next page's counts are more than a page's own; behind the last page stand zeros.
pub(crate) open spec fn more_by(words: HloMeaning, (r, g): (u64, u64)) -> HloMeaning {
    let to = deep_of(Element::F32, r, g, 32);
    let upto = upto_by(words, (r, g));
    let later = means::slice(
        sliced_from(3, 1, 1),
        upto,
        deep_of(Element::F32, r, (g - 1) as u64, 32),
    );
    let none = same_everywhere(0, deep_of(Element::F32, r, 1, 32));
    means::binary(BinaryOperation::Subtract, means::concatenate(1, seq![later, none], to), upto, to)
}

/// What each page that is passed adds: that, how many it has, and 1.
pub(crate) open spec fn adds_by(words: HloMeaning, (r, g): (u64, u64)) -> HloMeaning {
    let single = deep_of(Element::F32, r, g, 1);
    let all = means::concatenate(
        2,
        seq![
            more_by(words, (r, g)),
            means::reshape(per_by(words, (r, g)), single),
            same_everywhere(1, single),
        ],
        deep_of(Element::F32, r, g, 34),
    );
    means::convert(all, deep_of(Element::Bf16, r, g, 34))
}

/// What each place has got of the pages that it has passed.
pub(crate) open spec fn got_by(words: HloMeaning, (r, g, m): (u64, u64, u64)) -> HloMeaning {
    means::dot(
        (seq![0usize], seq![0usize]),
        (seq![2usize], seq![1usize]),
        passed_by(words, (r, g, m)),
        adds_by(words, (r, g)),
        deep_of(Element::F32, r, m, 34),
    )
}

/// The first page's counts.
pub(crate) open spec fn first_by(words: HloMeaning, (r, g): (u64, u64)) -> HloMeaning {
    let first = means::slice(
        sliced_from(3, 1, 0),
        upto_by(words, (r, g)),
        deep_of(Element::F32, r, 1, 32),
    );
    means::reshape(first, long_of(Element::F32, r, 32))
}

/// One of the last two numbers that a place has got.
pub(crate) open spec fn single_by(got: HloMeaning, at: u64, (r, m): (u64, u64)) -> HloMeaning {
    let one = means::slice(sliced_from(3, 2, at), got, deep_of(Element::F32, r, m, 1));
    means::reshape(one, long_of(Element::F32, r, m))
}

/// 1 at each bit of its page that a place is behind.
pub(crate) open spec fn short_by(
    (got, first): (HloMeaning, HloMeaning),
    (r, m): (u64, u64),
) -> HloMeaning {
    let every = deep_of(Element::F32, r, m, 32);
    let short = means::compare(
        Order::Le,
        its_page_by((got, first), (r, m)),
        means::broadcast(seq![0usize, 1usize], wanted_by(got, (r, m)), every),
        deep_of(Element::Bool, r, m, 32),
    );
    means::convert(short, deep_of(Element::I32, r, m, 32))
}

/// The calls of `placed`.
pub(crate) open spec fn placed_by(
    (got, first): (HloMeaning, HloMeaning),
    (r, g, m): (u64, u64, u64),
) -> HloMeaning {
    let list = long_of(Element::I32, r, m);
    let bit = means::reduce(Fold::Add, seq![2usize], short_by((got, first), (r, m)), list);
    let page = means::convert(single_by(got, 33, (r, m)), list);
    entry_by((page, bit), (r, g, m))
}

/// The calls of `listed`.
pub(crate) open spec fn listed_by(words: HloMeaning, (r, g, m): (u64, u64, u64)) -> HloMeaning {
    placed_by((got_by(words, (r, g, m)), first_by(words, (r, g))), (r, g, m))
}

// ---------------------------------------------------------------- Whole numbers, and their sums
/// The whole number `n`, as a float has it.
pub(crate) open spec fn whole_real(n: int) -> HloNum {
    HloNum::Real(n as real)
}

/// The first `n` of `f` together.
pub(crate) open spec fn total(f: spec_fn(int) -> int, n: int) -> int
    decreases n,
{
    if n <= 0 {
        0
    } else {
        total(f, n - 1) + f(n - 1)
    }
}

/// A sum of those in front alone.
pub(crate) proof fn lemma_sum_in_front(
    p: spec_fn(int) -> bool,
    f: spec_fn(int) -> int,
    m: int,
    n: int,
)
    requires
        0 <= m <= n,
        forall|k: int| 0 <= k < n ==> (#[trigger] p(k) <==> k < m),
    ensures
        sum_among(p, f, n) == total(f, m),
    decreases n,
{
    if 0 < n {
        assert(p(n - 1) <==> n - 1 < m);
        if m == n {
            lemma_sum_in_front(p, f, n - 1, n - 1);
        } else {
            lemma_sum_in_front(p, f, m, n - 1);
        }
    }
}

/// Steps from one value to the next add up to the way from the first to the last.
proof fn lemma_steps(v: spec_fn(int) -> int, f: spec_fn(int) -> int, m: int)
    requires
        0 <= m,
        forall|q: int| 0 <= q < m ==> #[trigger] f(q) == v(q + 1) - v(q),
    ensures
        total(f, m) == v(m) - v(0),
    decreases m,
{
    if 0 < m {
        lemma_steps(v, f, m - 1);
        assert(f(m - 1) == v((m - 1) + 1) - v(m - 1));
    }
}

/// As many ones are as many.
proof fn lemma_ones(f: spec_fn(int) -> int, m: int)
    requires
        0 <= m,
        forall|q: int| 0 <= q < m ==> #[trigger] f(q) == 1,
    ensures
        total(f, m) == m,
    decreases m,
{
    if 0 < m {
        lemma_ones(f, m - 1);
        assert(f(m - 1) == 1);
    }
}

/// A count of those up to `b` alone.
proof fn lemma_count_cut(p: spec_fn(int) -> bool, q: spec_fn(int) -> bool, b: int, n: int)
    requires
        0 <= b && 0 <= n,
        forall|k: int| 0 <= k < n ==> (#[trigger] p(k) <==> q(k) && k <= b),
    ensures
        count(p, n) == count(
            q,
            if n <= b {
                n
            } else {
                b + 1
            },
        ),
    decreases n,
{
    if 0 < n {
        lemma_count_cut(p, q, b, n - 1);
        assert(p(n - 1) <==> q(n - 1) && n - 1 <= b);
    }
}

// ---------------------------------------------------------------- A row of truths
/// The taken entries of row `t`.
pub(crate) open spec fn taken_by(
    words: HloMeaning,
    (r, g): (u64, u64),
    w: RunStart,
    (c, t): (int, int),
) -> spec_fn(int) -> bool {
    |k: int| is_taken(opened_by(words, r, g)(w), c, t, k)
}

/// Each of the row's elements is a truth, in a program of these sizes.
pub(crate) open spec fn is_row_of_truths(
    words: HloMeaning,
    (r, g): (u64, u64),
    w: RunStart,
    (c, t): (int, int),
) -> bool {
    &&& w.exact && 0 <= t < r && 2 <= g <= 0x8000
    &&& forall|p: int, i: int|
        0 <= p < g && 0 <= i < 32 ==> #[trigger] cell(opened_by(words, r, g)(w), c, t, p * 32 + i)
            == truth(taken_by(words, (r, g), w, (c, t))(32 * p + i))
}

/// An integer and a bit have some integer in common, whatever the first is.
proof fn lemma_some_integer(x: int, y: int)
    ensures
        two(BinaryOperation::And, Element::U32, HloNum::Int(x), HloNum::Int(y)) is Int,
{
    reveal(two);
    reveal(two_integers);
    let (p, q) = (pattern(Element::U32, x), pattern(Element::U32, y));
    assert(0 <= p < 0x1_0000_0000 && 0 <= q < 0x1_0000_0000);
    let (a, b) = (p as u64, q as u64);
    assert((a & b) < 0x1_0000_0000) by (bit_vector)
        requires
            a < 0x1_0000_0000,
    ;
}

/// **The bits of a word that is there are truths**, whatever integer it is.
proof fn lemma_truths_of_a_word(
    words: HloMeaning,
    (r, g): (u64, u64),
    w: RunStart,
    (c, t, p, i): (int, int, int, int),
)
    requires
        0 <= t < r && 0 <= p < g && 0 <= i < 32 && g <= 0x8000,
        cell(words(w), c, t, p) is Int,
    ensures
        cell(opened_by(words, r, g)(w), c, t, p * 32 + i) == truth(
            is_taken(opened_by(words, r, g)(w), c, t, p * 32 + i),
        ),
{
    let to = deep_of(Element::U32, r, g, 32);
    let spread = means::broadcast(seq![0usize, 1usize], words, to);
    let its = means::binary(BinaryOperation::And, spread, bits_by(r, g), to);
    let on = means::compare(
        Order::Ne,
        its,
        same_everywhere(0, to),
        deep_of(Element::Bool, r, g, 32),
    );
    lemma_spread(words, to, w, (c, t, p, i));
    lemma_bit(r, g, w, (c, t, p, i));
    lemma_some_integer(cell(words(w), c, t, p)->Int_0, deep(bits_by(r, g)(w), c, t, p, i)->Int_0);
    assert(deep(same_everywhere(0, to)(w), c, t, p, i) == HloNum::Int(0)) by {
        reveal(number);
    }
    let x = deep(its(w), c, t, p, i);
    assert(x is Int);
    assert(deep(on(w), c, t, p, i) == truth(x->Int_0 != 0)) by {
        reveal(compared);
    }
    lemma_three(r, g, 32, t, p, i);
    assert(cell(opened_by(words, r, g)(w), c, t, p * 32 + i) == deep(on(w), c, t, p, i));
}

/// The row's words are there, so its elements are truths.
proof fn lemma_row_of_truths(words: HloMeaning, (r, g): (u64, u64), w: RunStart, (c, t): (int, int))
    requires
        w.exact && 0 <= t < r && 2 <= g <= 0x8000,
        forall|p: int| 0 <= p < g ==> (#[trigger] place_at(words(w), c, t, p)) is Int,
    ensures
        is_row_of_truths(words, (r, g), w, (c, t)),
{
    assert forall|p: int, i: int| 0 <= p < g && 0 <= i < 32 implies #[trigger] cell(
        opened_by(words, r, g)(w),
        c,
        t,
        p * 32 + i,
    ) == truth(taken_by(words, (r, g), w, (c, t))(32 * p + i)) by {
        assert(place_at(words(w), c, t, p) is Int);
        lemma_truths_of_a_word(words, (r, g), w, (c, t, p, i));
    }
}

/// An element of the square.
proof fn lemma_square(n: u64, w: RunStart, c: int, k: int, b: int)
    requires
        w.exact && n <= 0x8000,
        0 <= k < n && 0 <= b < n,
    ensures
        cell(square_by(n)(w), c, k, b) == whole_real(
            if k <= b {
                1
            } else {
                0
            },
        ),
{
    let ints = long_of(Element::I32, n, n);
    let i = seq![k, b];
    assert((means::iota(0, ints)(w).at)(c, i) == HloNum::Int(k) && (means::iota(1, ints)(w).at)(
        c,
        i,
    ) == HloNum::Int(b)) by {
        reveal(converted);
    }
    reveal(compared);
    reveal(converted);
}

/// An element of the truths as numbers.
proof fn lemma_one(
    words: HloMeaning,
    (r, g): (u64, u64),
    w: RunStart,
    (c, t, p, k): (int, int, int, int),
)
    requires
        is_row_of_truths(words, (r, g), w, (c, t)),
        0 <= p < g && 0 <= k < 32,
    ensures
        deep(ones_by(words, (r, g))(w), c, t, p, k) == whole_real(
            if taken_by(words, (r, g), w, (c, t))(32 * p + k) {
                1
            } else {
                0
            },
        ),
{
    lemma_three(r, g, 32, t, p, k);
    lemma_two(r, (g * 32) as u64, t, p * 32 + k);
    let on = opened_by(words, r, g)(w);
    assert(on.ty.shape == seq![r, (g * 32) as u64]);
    assert(cell(on, c, t, p * 32 + k) == truth(taken_by(words, (r, g), w, (c, t))(32 * p + k)));
    assert(deep(pages_by(words, (r, g))(w), c, t, p, k) == cell(on, c, t, p * 32 + k));
    reveal(converted);
}

// ---------------------------------------------------------------- The counts of the pages
/// How many of page `p` are true up to and with bit `b`; none behind the last page.
pub(crate) open spec fn in_page(taken: spec_fn(int) -> bool, g: int, p: int, b: int) -> int {
    if p < g {
        count(taken, 32 * p + b + 1) - before_page(taken, p)
    } else {
        0
    }
}

/// How many page `p` has.
pub(crate) open spec fn on_page(taken: spec_fn(int) -> bool, p: int) -> int {
    before_page(taken, p + 1) - before_page(taken, p)
}

/// They are between 0 and 32.
proof fn lemma_few_on_a_page(taken: spec_fn(int) -> bool, g: int, p: int, b: int)
    requires
        0 <= p && 0 <= b < 32,
    ensures
        0 <= in_page(taken, g, p, b) <= 32 && 0 <= on_page(taken, p) <= 32,
        p < g ==> in_page(taken, g, p, 31) == on_page(taken, p),
{
    lemma_count_grows(taken, 32 * p, 32 * p + b + 1);
    lemma_count_grows(taken, 32 * p, 32 * (p + 1));
}

/// The counts inside a page.
proof fn lemma_upto(
    words: HloMeaning,
    (r, g): (u64, u64),
    w: RunStart,
    (c, t, p, b): (int, int, int, int),
)
    requires
        is_row_of_truths(words, (r, g), w, (c, t)),
        0 <= p < g && 0 <= b < 32,
    ensures
        deep(upto_by(words, (r, g))(w), c, t, p, b) == whole_real(
            in_page(taken_by(words, (r, g), w, (c, t)), g as int, p, b),
        ),
{
    let taken = taken_by(words, (r, g), w, (c, t));
    let (ones, square) = (ones_by(words, (r, g)), square_by(32));
    let mine = |k: int| taken(32 * p + k);
    let cut = |k: int| taken(32 * p + k) && k <= b;
    let terms = |k: int| term(deep(ones(w), c, t, p, k), cell(square(w), c, k, b));
    assert forall|k: int| 0 <= k < 32 implies #[trigger] terms(k) == HloNum::Real(
        if cut(k) {
            one_each_token()(k) as real
        } else {
            0real
        },
    ) by {
        lemma_one(words, (r, g), w, (c, t, p, k));
        lemma_square(32, w, c, k, b);
        lemma_term(
            if taken(32 * p + k) {
                1real
            } else {
                0real
            },
            k <= b,
        );
    }
    lemma_folded_whole(terms, cut, one_each_token(), 32);
    lemma_count_cut(cut, mine, b, 32);
    lemma_count_from(taken, 32 * p, b + 1);
    assert(count(mine, b + 1) == count(taken, 32 * p + (b + 1)) - count(taken, 32 * p));
    lemma_runs_product(
        (ones, square),
        deep_of(Element::F32, r, g, 32),
        (r, g, 32),
        w,
        (c, t, p, b),
    );
}

/// How many a page has.
proof fn lemma_per(words: HloMeaning, (r, g): (u64, u64), w: RunStart, (c, t, p): (int, int, int))
    requires
        is_row_of_truths(words, (r, g), w, (c, t)),
        0 <= p < g,
    ensures
        cell(per_by(words, (r, g))(w), c, t, p) == whole_real(
            on_page(taken_by(words, (r, g), w, (c, t)), p),
        ),
        cell(few_by(words, (r, g))(w), c, t, p) == whole_real(
            on_page(taken_by(words, (r, g), w, (c, t)), p),
        ),
{
    let upto = upto_by(words, (r, g));
    lemma_upto(words, (r, g), w, (c, t, p, 31));
    lemma_few_on_a_page(taken_by(words, (r, g), w, (c, t)), g as int, p, 31);
    lemma_single(upto, 31, (r, g), w, (c, t, p));
    reveal(converted);
}

/// A slice of one number of the last of three dimensions, as two.
proof fn lemma_single(
    x: HloMeaning,
    at: u64,
    (r, m): (u64, u64),
    w: RunStart,
    (c, t, j): (int, int, int),
)
    requires
        w.exact && 0 <= t < r && 0 <= j < m,
    ensures
        cell(single_by(x, at, (r, m))(w), c, t, j) == deep(x(w), c, t, j, at as int),
{
    let from = sliced_from(3, 2, at);
    let one = means::slice(from, x, deep_of(Element::F32, r, m, 1));
    let (i, back) = (seq![t, j, 0int], seq![t, j, at as int]);
    vstd::arithmetic::mul::lemma_mul_basics(m as int);
    vstd::arithmetic::mul::lemma_mul_basics(j);
    lemma_three(r, m, 1, t, j, 0);
    assert(seq![r, (m * 1) as u64] =~= seq![r, m]);
    assert(cell(single_by(x, at, (r, m))(w), c, t, j) == deep(one(w), c, t, j, 0));
    assert(Seq::new(3, |d: int| i[d] + from[d]) =~= back);
}

/// How many a page has with all before it.
proof fn lemma_behind(
    words: HloMeaning,
    (r, g): (u64, u64),
    w: RunStart,
    (c, t, p): (int, int, int),
)
    requires
        is_row_of_truths(words, (r, g), w, (c, t)),
        0 <= p < g,
    ensures
        cell(behind_by(words, (r, g))(w), c, t, p) == whole_real(
            before_page(taken_by(words, (r, g), w, (c, t)), p + 1),
        ),
{
    let taken = taken_by(words, (r, g), w, (c, t));
    let (few, square) = (few_by(words, (r, g)), square_by(g));
    let (own, upto) = (|q: int| on_page(taken, q), |q: int| q <= p);
    let terms = |k: int| term(cell(few(w), c, t, k), cell(square(w), c, k, p));
    assert forall|k: int| 0 <= k < g implies #[trigger] terms(k) == HloNum::Real(
        if upto(k) {
            own(k) as real
        } else {
            0real
        },
    ) by {
        lemma_per(words, (r, g), w, (c, t, k));
        lemma_square(g, w, c, k, p);
        lemma_term(own(k) as real, k <= p);
    }
    lemma_folded_whole(terms, upto, own, g as int);
    lemma_sum_in_front(upto, own, p + 1, g as int);
    let v = |q: int| before_page(taken, q);
    lemma_steps(v, own, p + 1);
    assert(v(0) == 0);
    lemma_line_product((few, square), long_of(Element::F32, r, g), (r, g), w, (c, t, p));
}

// ---------------------------------------------------------------- What a place has passed
/// Whether place `j` has passed page `p`.
proof fn lemma_passed(
    words: HloMeaning,
    (r, g, m): (u64, u64, u64),
    w: RunStart,
    (c, t, j, p): (int, int, int, int),
)
    requires
        is_row_of_truths(words, (r, g), w, (c, t)),
        0 <= j < m <= 0x10_0000 && 0 <= p < g,
    ensures
        deep(passed_by(words, (r, g, m))(w), c, t, j, p) == whole_real(
            if p < pages_passed(taken_by(words, (r, g), w, (c, t)), j, g as int) {
                1
            } else {
                0
            },
        ),
{
    let taken = taken_by(words, (r, g), w, (c, t));
    let every = deep_of(Element::F32, r, m, g);
    lemma_behind(words, (r, g), w, (c, t, p));
    lemma_spread(behind_by(words, (r, g)), every, w, (c, t, j, p));
    lemma_pages_passed(taken, j, g as int);
    assert(before_page(taken, p + 1) <= j <==> p < pages_passed(taken, j, g as int));
    assert(deep(index_by(1, every)(w), c, t, j, p) == whole_real(j)) by {
        reveal(converted);
    }
    reveal(compared);
    reveal(converted);
}

/// What page `p` adds to number `x` of a place that passes it.
pub(crate) open spec fn added(taken: spec_fn(int) -> bool, g: int, x: int, p: int) -> int {
    if x < 32 {
        in_page(taken, g, p + 1, x) - in_page(taken, g, p, x)
    } else if x == 32 {
        on_page(taken, p)
    } else {
        1
    }
}

/// The differences of the counts.
proof fn lemma_more(
    words: HloMeaning,
    (r, g): (u64, u64),
    w: RunStart,
    (c, t, p, b): (int, int, int, int),
)
    requires
        is_row_of_truths(words, (r, g), w, (c, t)),
        0 <= p < g && 0 <= b < 32,
    ensures
        deep(more_by(words, (r, g))(w), c, t, p, b) == whole_real(
            added(taken_by(words, (r, g), w, (c, t)), g as int, b, p),
        ),
{
    let taken = taken_by(words, (r, g), w, (c, t));
    let upto = upto_by(words, (r, g));
    let from = sliced_from(3, 1, 1);
    let later = means::slice(from, upto, deep_of(Element::F32, r, (g - 1) as u64, 32));
    let none = same_everywhere(0, deep_of(Element::F32, r, 1, 32));
    let parts = means::all_in(seq![later, none], w);
    let i = seq![t, p, b];
    lemma_upto(words, (r, g), w, (c, t, p, b));
    assert(parts =~= seq![later(w), none(w)]);
    assert(behind(parts, 1, c, i) == whole_real(in_page(taken, g as int, p + 1, b))) by {
        reveal_with_fuel(behind, 3);
        if p < g - 1 {
            lemma_upto(words, (r, g), w, (c, t, p + 1, b));
            assert(Seq::new(3, |d: int| i[d] + from[d]) =~= seq![t, p + 1, b]);
        } else {
            assert(parts.drop_first() =~= seq![none(w)]);
            reveal(number);
        }
    }
    reveal(two);
    reveal(two_reals);
}

/// What a page adds.
proof fn lemma_adds(
    words: HloMeaning,
    (r, g): (u64, u64),
    w: RunStart,
    (c, t, p, x): (int, int, int, int),
)
    requires
        is_row_of_truths(words, (r, g), w, (c, t)),
        0 <= p < g && 0 <= x < 34,
    ensures
        deep(adds_by(words, (r, g))(w), c, t, p, x) == whole_real(
            added(taken_by(words, (r, g), w, (c, t)), g as int, x, p),
        ),
{
    let single = deep_of(Element::F32, r, g, 1);
    let (more, per) = (more_by(words, (r, g)), means::reshape(per_by(words, (r, g)), single));
    let one = same_everywhere(1, single);
    let parts = means::all_in(seq![more, per, one], w);
    let i = seq![t, p, x];
    assert(parts =~= seq![more(w), per(w), one(w)]);
    assert(parts.drop_first() =~= seq![per(w), one(w)]);
    assert(parts.drop_first().drop_first() =~= seq![one(w)]);
    reveal_with_fuel(behind, 4);
    if x < 32 {
        lemma_more(words, (r, g), w, (c, t, p, x));
        assert(behind(parts, 2, c, i) == deep(more(w), c, t, p, x));
    } else if x == 32 {
        lemma_per(words, (r, g), w, (c, t, p));
        let at = i.update(2, 0);
        assert(at =~= seq![t, p, 0]);
        lemma_as_a_page(per_by(words, (r, g)), (r, g), w, (c, t, p));
        assert(behind(parts, 2, c, i) == deep(per(w), c, t, p, 0));
    } else {
        let at = i.update(2, 1).update(2, 0);
        assert(behind(parts, 2, c, i) == whole_real(1)) by {
            assert(i.update(2, x - 32) =~= seq![t, p, 1int]);
            reveal(number);
        }
    }
    reveal(converted);
}

/// A table as one of pages of one number.
proof fn lemma_as_a_page(x: HloMeaning, (r, g): (u64, u64), w: RunStart, (c, t, p): (int, int, int))
    requires
        w.exact && 0 <= t < r && 0 <= p < g,
        x(w).ty.shape == seq![r, g],
    ensures
        deep(means::reshape(x, deep_of(Element::F32, r, g, 1))(w), c, t, p, 0) == cell(
            x(w),
            c,
            t,
            p,
        ),
{
    vstd::arithmetic::mul::lemma_mul_basics(g as int);
    vstd::arithmetic::mul::lemma_mul_basics(p);
    lemma_three(r, g, 1, t, p, 0);
    assert(seq![r, (g * 1) as u64] =~= seq![r, g]);
    lemma_two(r, g, t, p);
}

/// Folding away the last of three dimensions of one value with the middle one of another, line by
/// line of both: what the indices are.
pub(crate) proof fn lemma_lines_of_both(t: int, j: int, x: int, k: int)
    ensures
        left_of(3, seq![0usize] + seq![2usize]) == seq![1int],
        left_of(3, seq![0usize] + seq![1usize]) == seq![2int],
        woven(3, seq![0usize] + seq![2usize], seq![t, k], seq![j]) == seq![t, j, k],
        woven(3, seq![0usize] + seq![1usize], seq![t, k], seq![x]) == seq![t, k, x],
{
    let (a, b) = (seq![0usize] + seq![2usize], seq![0usize] + seq![1usize]);
    reveal_with_fuel(left_of, 4);
    assert(a[0] == 0usize && a[1] == 2usize && b[0] == 0usize && b[1] == 1usize);
    assert(a.contains(0usize) && a.contains(2usize) && !a.contains(1usize));
    assert(b.contains(0usize) && b.contains(1usize) && !b.contains(2usize));
    assert(left_of(0, a) =~= Seq::<int>::empty() && left_of(0, b) =~= Seq::<int>::empty());
    assert(left_of(1, a) =~= Seq::<int>::empty() && left_of(1, b) =~= Seq::<int>::empty());
    assert(left_of(2, a) =~= seq![1int] && left_of(2, b) =~= Seq::<int>::empty());
    let (la, lb) = (left_of(3, a), left_of(3, b));
    assert(la =~= seq![1int] && lb =~= seq![2int]);
    assert(la.len() == 1 && lb.len() == 1);
    assert(la[0] == 1int);
    assert(lb[0] == 2int);
    assert(la.contains(1int));
    assert(lb.contains(2int));
    assert(a.index_of(0usize) == 0 && a.index_of(2usize) == 1 && la.index_of(1int) == 0);
    assert(b.index_of(0usize) == 0 && b.index_of(1usize) == 1 && lb.index_of(2int) == 0);
    assert(woven(3, a, seq![t, k], seq![j]) =~= seq![t, j, k]);
    assert(woven(3, b, seq![t, k], seq![x]) =~= seq![t, k, x]);
}

/// Row by row the product of the places with the pages.
proof fn lemma_rows_product(
    of: (HloMeaning, HloMeaning),
    to: Ty,
    (r, m, g, n): (u64, u64, u64, u64),
    w: RunStart,
    (c, t, j, x): (int, int, int, int),
)
    requires
        w.exact && to.element is F32,
        of.0(w).ty.shape == seq![r, m, g] && of.1(w).ty.shape == seq![r, g, n],
    ensures
        deep(
            means::dot((seq![0usize], seq![0usize]), (seq![2usize], seq![1usize]), of.0, of.1, to)(
                w,
            ),
            c,
            t,
            j,
            x,
        ) == folded(
            Fold::Add,
            Element::F32,
            |k: int| term(deep(of.0(w), c, t, j, k), deep(of.1(w), c, t, k, x)),
            g as int,
        ),
{
    let (vx, vy) = (of.0(w), of.1(w));
    let ix = seq![t, j, x];
    let (dx, dy) = (seq![0usize] + seq![2usize], seq![0usize] + seq![1usize]);
    let sizes = lengths(vx.ty.shape, seq![2usize]);
    let (rx, ry) = (vx.ty.shape.len(), vy.ty.shape.len());
    let n0 = seq![0usize].len() as int;
    let left = n0 + left_of(rx, dx).len();
    let f = |k: int|
        two(
            BinaryOperation::Multiply,
            Element::F32,
            (vx.at)(c, woven(rx, dx, ix.take(n0) + unflat(sizes, k), ix.subrange(n0, left))),
            (vy.at)(c, woven(ry, dy, ix.take(n0) + unflat(sizes, k), ix.skip(left))),
        );
    let h = |k: int| term(deep(vx, c, t, j, k), deep(vy, c, t, k, x));
    assert(sizes =~= seq![g]);
    lemma_lines_of_both(t, j, x, 0);
    assert(left == 2);
    assert(ix.subrange(n0, left) =~= seq![j] && ix.skip(left) =~= seq![x]);
    assert(volume(seq![g]) == g) by {
        reveal_with_fuel(volume, 2);
        assert(seq![g].drop_last() =~= Seq::<u64>::empty());
    }
    assert forall|k: int| 0 <= k < g implies #[trigger] f(k) == h(k) by {
        lemma_one_index(g, k);
        assert(ix.take(n0) + unflat(sizes, k) =~= seq![t, k]);
        lemma_lines_of_both(t, j, x, k);
    }
    lemma_same_fold(Element::F32, f, h, g as int);
    reveal(dot);
}

/// What a place has got in number `x`.
pub(crate) open spec fn got_of(taken: spec_fn(int) -> bool, g: int, x: int, p: int) -> int {
    if x < 32 {
        in_page(taken, g, p, x) - in_page(taken, g, 0, x)
    } else if x == 32 {
        before_page(taken, p)
    } else {
        p
    }
}

/// **The numbers of the page behind those that the place has passed.**
proof fn lemma_got(
    words: HloMeaning,
    (r, g, m): (u64, u64, u64),
    w: RunStart,
    (c, t, j, x): (int, int, int, int),
)
    requires
        is_row_of_truths(words, (r, g), w, (c, t)),
        0 <= j < m <= 0x10_0000 && 0 <= x < 34,
    ensures
        ({
            let taken = taken_by(words, (r, g), w, (c, t));
            let p = pages_passed(taken, j, g as int);
            deep(got_by(words, (r, g, m))(w), c, t, j, x) == whole_real(
                got_of(taken, g as int, x, p),
            )
        }),
{
    let taken = taken_by(words, (r, g), w, (c, t));
    let n = pages_passed(taken, j, g as int);
    let (passed, adds) = (passed_by(words, (r, g, m)), adds_by(words, (r, g)));
    let (own, front) = (|q: int| added(taken, g as int, x, q), |q: int| q < n);
    let terms = |k: int| term(deep(passed(w), c, t, j, k), deep(adds(w), c, t, k, x));
    lemma_pages_passed(taken, j, g as int);
    assert forall|k: int| 0 <= k < g implies #[trigger] terms(k) == HloNum::Real(
        if front(k) {
            own(k) as real
        } else {
            0real
        },
    ) by {
        lemma_passed(words, (r, g, m), w, (c, t, j, k));
        lemma_adds(words, (r, g), w, (c, t, k, x));
        lemma_term(own(k) as real, k < n);
        lemma_turned(own(k) as real, k < n);
    }
    lemma_folded_whole(terms, front, own, g as int);
    lemma_sum_in_front(front, own, n, g as int);
    if x < 32 {
        lemma_steps(|q: int| in_page(taken, g as int, q, x), own, n);
    } else if x == 32 {
        lemma_steps(|q: int| before_page(taken, q), own, n);
        assert(before_page(taken, 0) == 0);
    } else {
        lemma_ones(own, n);
    }
    lemma_rows_product(
        (passed, adds),
        deep_of(Element::F32, r, m, 34),
        (r, m, g, 34),
        w,
        (c, t, j, x),
    );
}

/// A term with its factors the other way round.
proof fn lemma_turned(a: real, b: bool)
    ensures
        term(
            HloNum::Real(
                if b {
                    1real
                } else {
                    0real
                },
            ),
            HloNum::Real(a),
        ) == term(
            HloNum::Real(a),
            HloNum::Real(
                if b {
                    1real
                } else {
                    0real
                },
            ),
        ),
{
    reveal(two);
    reveal(two_reals);
    if b {
        assert(a * 1real == 1real * a);
    } else {
        assert(a * 0real == 0real * a);
    }
}

// ---------------------------------------------------------------- The place
/// A first page's count.
proof fn lemma_first(words: HloMeaning, (r, g): (u64, u64), w: RunStart, (c, t, b): (int, int, int))
    requires
        is_row_of_truths(words, (r, g), w, (c, t)),
        0 <= b < 32,
    ensures
        cell(first_by(words, (r, g))(w), c, t, b) == whole_real(
            in_page(taken_by(words, (r, g), w, (c, t)), g as int, 0, b),
        ),
{
    let upto = upto_by(words, (r, g));
    let from = sliced_from(3, 1, 0);
    let one = means::slice(from, upto, deep_of(Element::F32, r, 1, 32));
    let i = seq![t, 0int, b];
    lemma_upto(words, (r, g), w, (c, t, 0, b));
    lemma_three(r, 1, 32, t, 0, b);
    assert(seq![r, (1 * 32) as u64] =~= seq![r, 32]);
    assert(0 * 32 + b == b);
    assert(cell(first_by(words, (r, g))(w), c, t, b) == deep(one(w), c, t, 0, b));
    assert(Seq::new(3, |d: int| i[d] + from[d]) =~= i);
}

/// The counts of the page that a place stands on, or zeros behind the last.
pub(crate) open spec fn its_page_by(
    (got, first): (HloMeaning, HloMeaning),
    (r, m): (u64, u64),
) -> HloMeaning {
    let every = deep_of(Element::F32, r, m, 32);
    means::binary(
        BinaryOperation::Add,
        means::broadcast(seq![0usize, 2usize], first, every),
        means::slice(sliced_from(3, 2, 0), got, every),
        every,
    )
}

/// How many true ones a place wants on its page.
pub(crate) open spec fn wanted_by(got: HloMeaning, (r, m): (u64, u64)) -> HloMeaning {
    let list = long_of(Element::F32, r, m);
    means::binary(BinaryOperation::Subtract, index_by(1, list), single_by(got, 32, (r, m)), list)
}

/// Whether a place is behind bit `b` of its page, of any two values with these numbers: the page's
/// count less the first page's, the first page's, and what stands before the page.
proof fn lemma_short_of(
    (got, first): (HloMeaning, HloMeaning),
    (r, m): (u64, u64),
    w: RunStart,
    (c, t, j, b): (int, int, int, int),
    (own, one, before): (int, int, int),
)
    requires
        w.exact && 0 <= t < r && 0 <= j < m <= 0x10_0000 && 0 <= b < 32,
        deep(got(w), c, t, j, b) == whole_real(own - one),
        cell(first(w), c, t, b) == whole_real(one),
        deep(got(w), c, t, j, 32) == whole_real(before),
    ensures
        deep(short_by((got, first), (r, m))(w), c, t, j, b) == HloNum::Int(
            if own <= j - before {
                1
            } else {
                0
            },
        ),
{
    let (list, every) = (long_of(Element::F32, r, m), deep_of(Element::F32, r, m, 32));
    let from = sliced_from(3, 2, 0);
    let more = means::slice(from, got, every);
    let (page, wanted) = (its_page_by((got, first), (r, m)), wanted_by(got, (r, m)));
    let i = seq![t, j, b];
    lemma_spread(first, every, w, (c, t, j, b));
    lemma_single(got, 32, (r, m), w, (c, t, j));
    lemma_spread(wanted, every, w, (c, t, j, b));
    assert(Seq::new(3, |d: int| i[d] + from[d]) =~= i);
    assert(deep(more(w), c, t, j, b) == deep(got(w), c, t, j, b));
    assert(cell(index_by(1, list)(w), c, t, j) == whole_real(j)) by {
        reveal(converted);
    }
    assert(deep(page(w), c, t, j, b) == whole_real(own) && cell(wanted(w), c, t, j) == whole_real(
        j - before,
    )) by {
        reveal(two);
        reveal(two_reals);
    }
    reveal(compared);
    reveal(converted);
}

/// Whether the place is behind bit `b` of its page.
proof fn lemma_short(
    words: HloMeaning,
    (r, g, m): (u64, u64, u64),
    w: RunStart,
    (c, t, j, b): (int, int, int, int),
)
    requires
        is_row_of_truths(words, (r, g), w, (c, t)),
        0 <= j < m <= 0x10_0000 && 0 <= b < 32,
    ensures
        ({
            let taken = taken_by(words, (r, g), w, (c, t));
            let p = pages_passed(taken, j, g as int);
            let of = (got_by(words, (r, g, m)), first_by(words, (r, g)));
            deep(short_by(of, (r, m))(w), c, t, j, b) == HloNum::Int(
                if in_page(taken, g as int, p, b) <= j - before_page(taken, p) {
                    1
                } else {
                    0
                },
            )
        }),
{
    let taken = taken_by(words, (r, g), w, (c, t));
    let p = pages_passed(taken, j, g as int);
    lemma_first(words, (r, g), w, (c, t, b));
    lemma_got(words, (r, g, m), w, (c, t, j, b));
    lemma_got(words, (r, g, m), w, (c, t, j, 32));
    lemma_short_of(
        (got_by(words, (r, g, m)), first_by(words, (r, g))),
        (r, m),
        w,
        (c, t, j, b),
        (in_page(taken, g as int, p, b), in_page(taken, g as int, 0, b), before_page(taken, p)),
    );
}

/// How many bits of its page the place is behind, where there is such a page.
proof fn lemma_bits(
    words: HloMeaning,
    (r, g, m): (u64, u64, u64),
    w: RunStart,
    (c, t, j): (int, int, int),
)
    requires
        is_row_of_truths(words, (r, g), w, (c, t)),
        0 <= j < m <= 0x10_0000,
    ensures
        ({
            let taken = taken_by(words, (r, g), w, (c, t));
            let p = pages_passed(taken, j, g as int);
            let of = (got_by(words, (r, g, m)), first_by(words, (r, g)));
            let bit = means::reduce(
                Fold::Add,
                seq![2usize],
                short_by(of, (r, m)),
                long_of(Element::I32, r, m),
            );
            &&& cell(bit(w), c, t, j) is Int && 0 <= cell(bit(w), c, t, j)->Int_0 <= 32
            &&& p < g ==> cell(bit(w), c, t, j) == HloNum::Int(bits_passed(taken, j, p))
        }),
{
    let taken = taken_by(words, (r, g), w, (c, t));
    let p = pages_passed(taken, j, g as int);
    let of = (got_by(words, (r, g, m)), first_by(words, (r, g)));
    let short = short_by(of, (r, m));
    let passed = |b: int| in_page(taken, g as int, p, b) <= j - before_page(taken, p);
    let f = |k: int| deep(short(w), c, t, j, k);
    assert forall|k: int| 0 <= k < 32 implies #[trigger] f(k) == HloNum::Int(
        if passed(k) {
            one_each_token()(k)
        } else {
            0
        },
    ) by {
        lemma_short(words, (r, g, m), w, (c, t, j, k));
    }
    lemma_count_grows(passed, 0, 32);
    assert(count(passed, 0) == 0);
    lemma_folded_ints(Element::I32, f, passed, one_each_token(), 32);
    lemma_last_added(short, long_of(Element::I32, r, m), (r, m, 32), w, (c, t, j));
    if p < g {
        lemma_count_same(passed, |b: int| count(taken, 32 * p + b + 1) <= j, 32);
    }
}

/// The calls behind the page and the bit of a place.
pub(crate) open spec fn entry_by(
    (page, bit): (HloMeaning, HloMeaning),
    (r, g, m): (u64, u64, u64),
) -> HloMeaning {
    let list = long_of(Element::I32, r, m);
    let begins = means::binary(BinaryOperation::Multiply, page, same_everywhere(32, list), list);
    means::select(
        means::compare(
            Order::Lt,
            page,
            same_everywhere(g as int, list),
            long_of(Element::Bool, r, m),
        ),
        means::binary(BinaryOperation::Add, begins, bit, list),
        same_everywhere(-1, list),
        list,
    )
}

/// They make the entry, or -1 behind the last page.
proof fn lemma_entry(
    (page, bit): (HloMeaning, HloMeaning),
    (r, g, m): (u64, u64, u64),
    w: RunStart,
    (c, t, j): (int, int, int),
    (p, n): (int, int),
)
    requires
        g <= 0x8000 && 0 <= p <= g && 0 <= n <= 32,
        cell(page(w), c, t, j) == HloNum::Int(p) && cell(bit(w), c, t, j) == HloNum::Int(n),
    ensures
        cell(entry_by((page, bit), (r, g, m))(w), c, t, j) == HloNum::Int(
            if p < g {
                32 * p + n
            } else {
                -1
            },
        ),
{
    let list = long_of(Element::I32, r, m);
    assert(cell(same_everywhere(32, list)(w), c, t, j) == HloNum::Int(32) && cell(
        same_everywhere(g as int, list)(w),
        c,
        t,
        j,
    ) == HloNum::Int(g as int) && cell(same_everywhere(-1, list)(w), c, t, j) == HloNum::Int(-1))
        by {
        reveal(number);
    }
    reveal(compared);
    reveal(two);
    reveal(two_integers);
    reveal(select);
}

/// The number of a page, as an integer again.
proof fn lemma_page_number(p: int)
    requires
        0 <= p <= 0x8000,
    ensures
        converted(whole_real(p), Element::I32) == HloNum::Int(p),
{
    let a = p as real;
    assert(a.floor() == p);
    reveal(converted);
}

/// The entry of a place, of any two values that have its page and its bits.
proof fn lemma_placed_of(
    (got, first): (HloMeaning, HloMeaning),
    (r, g, m): (u64, u64, u64),
    w: RunStart,
    (c, t, j): (int, int, int),
    (p, n): (int, int),
)
    requires
        w.exact && g <= 0x8000 && 0 <= t < r && 0 <= j < m,
        0 <= p <= g && 0 <= n <= 32,
        deep(got(w), c, t, j, 33) == whole_real(p),
        cell(
            means::reduce(
                Fold::Add,
                seq![2usize],
                short_by((got, first), (r, m)),
                long_of(Element::I32, r, m),
            )(w),
            c,
            t,
            j,
        ) == HloNum::Int(n),
    ensures
        cell(placed_by((got, first), (r, g, m))(w), c, t, j) == HloNum::Int(
            if p < g {
                32 * p + n
            } else {
                -1
            },
        ),
{
    let list = long_of(Element::I32, r, m);
    let bit = means::reduce(Fold::Add, seq![2usize], short_by((got, first), (r, m)), list);
    let page = means::convert(single_by(got, 33, (r, m)), list);
    lemma_single(got, 33, (r, m), w, (c, t, j));
    lemma_page_number(p);
    assert(cell(page(w), c, t, j) == HloNum::Int(p));
    lemma_entry((page, bit), (r, g, m), w, (c, t, j), (p, n));
}

/// The place is right, of any two values that have its page and its bits.
proof fn lemma_placed_right(
    (got, first): (HloMeaning, HloMeaning),
    (r, g, m): (u64, u64, u64),
    taken: spec_fn(int) -> bool,
    w: RunStart,
    (c, t, j): (int, int, int),
)
    requires
        w.exact && 2 <= g <= 0x8000 && 0 <= t < r && 0 <= j < m,
        ({
            let p = pages_passed(taken, j, g as int);
            let bit = means::reduce(
                Fold::Add,
                seq![2usize],
                short_by((got, first), (r, m)),
                long_of(Element::I32, r, m),
            );
            &&& deep(got(w), c, t, j, 33) == whole_real(p)
            &&& cell(bit(w), c, t, j) is Int && 0 <= cell(bit(w), c, t, j)->Int_0 <= 32
            &&& p < g ==> cell(bit(w), c, t, j) == HloNum::Int(bits_passed(taken, j, p))
        }),
    ensures
        ({
            let n = place_at(placed_by((got, first), (r, g, m))(w), c, t, j);
            n is Int && is_place(taken, g * 32, j, n->Int_0)
        }),
{
    let p = pages_passed(taken, j, g as int);
    let bit = means::reduce(
        Fold::Add,
        seq![2usize],
        short_by((got, first), (r, m)),
        long_of(Element::I32, r, m),
    );
    lemma_place(taken, j, g as int);
    lemma_placed_of((got, first), (r, g, m), w, (c, t, j), (p, cell(bit(w), c, t, j)->Int_0));
}

/// **Each place of the list is right.**
proof fn lemma_placed(
    words: HloMeaning,
    (r, g, m): (u64, u64, u64),
    w: RunStart,
    (c, t, j): (int, int, int),
)
    requires
        is_row_of_truths(words, (r, g), w, (c, t)),
        0 <= j < m <= 0x10_0000,
    ensures
        ({
            let n = place_at(listed_by(words, (r, g, m))(w), c, t, j);
            n is Int && is_place(taken_by(words, (r, g), w, (c, t)), g * 32, j, n->Int_0)
        }),
{
    let taken = taken_by(words, (r, g), w, (c, t));
    let (got, first) = (got_by(words, (r, g, m)), first_by(words, (r, g)));
    lemma_got(words, (r, g, m), w, (c, t, j, 33));
    lemma_bits(words, (r, g, m), w, (c, t, j));
    lemma_placed_right((got, first), (r, g, m), taken, w, (c, t, j));
}

// ---------------------------------------------------------------- That the counting is exact
/// A whole number from -32 to 32, as a float has it.
pub(crate) open spec fn is_small(x: HloNum) -> bool {
    x matches HloNum::Real(a) && -32real <= a <= 32real && a == a.floor() as real
}

/// Both factors and their product are such numbers.
pub(crate) open spec fn is_small_term(x: HloNum, y: HloNum) -> bool {
    is_small(x) && is_small(y) && is_small(term(x, y))
}

/// **Each factor of the three products of `listed`, and each of their terms, is a whole number
/// from -32 to 32**, for a row whose words are there, and no product has more than 2^15 terms.
// verus-lint: allow(no-new-open-spec): what `listed` promises of its own products, which its proof unfolds
#[verifier::opaque]
pub open(crate) spec fn counts_are_exact(words: HloMeaning, (r, g, m): (u64, u64, u64)) -> bool {
    &&& g <= 0x8000
    &&& forall|w: RunStart, c: int, t: int| #[trigger]
        is_row_of_truths(words, (r, g), w, (c, t)) ==> {
            &&& forall|p: int, k: int, b: int|
                0 <= p < g && 0 <= k < 32 && 0 <= b < 32 ==> is_small_term(
                    #[trigger] deep(ones_by(words, (r, g))(w), c, t, p, k),
                    #[trigger] cell(square_by(32)(w), c, k, b),
                )
            &&& forall|k: int, p: int|
                0 <= k < g && 0 <= p < g ==> is_small_term(
                    #[trigger] cell(few_by(words, (r, g))(w), c, t, k),
                    #[trigger] cell(square_by(g)(w), c, k, p),
                )
            &&& forall|j: int, k: int, x: int|
                0 <= j < m && 0 <= k < g && 0 <= x < 34 ==> is_small_term(
                    #[trigger] deep(passed_by(words, (r, g, m))(w), c, t, j, k),
                    #[trigger] deep(adds_by(words, (r, g))(w), c, t, k, x),
                )
        }
}

/// A small number and one that is 0 or 1.
proof fn lemma_small(n: int, b: bool)
    requires
        -32 <= n <= 32,
    ensures
        ({
            let one = whole_real(
                if b {
                    1
                } else {
                    0
                },
            );
            is_small_term(whole_real(n), one) && is_small_term(one, whole_real(n))
        }),
{
    lemma_term(n as real, b);
    lemma_turned(n as real, b);
    assert((n as real).floor() == n);
    assert(0real.floor() == 0 && 1real.floor() == 1);
}

/// It is so.
proof fn lemma_exact(words: HloMeaning, (r, g, m): (u64, u64, u64))
    requires
        2 <= g <= 0x8000 && m <= 0x10_0000,
    ensures
        counts_are_exact(words, (r, g, m)),
{
    reveal(counts_are_exact);
    assert forall|w: RunStart, c: int, t: int| #[trigger]
        is_row_of_truths(words, (r, g), w, (c, t)) implies {
        &&& forall|p: int, k: int, b: int|
            0 <= p < g && 0 <= k < 32 && 0 <= b < 32 ==> is_small_term(
                #[trigger] deep(ones_by(words, (r, g))(w), c, t, p, k),
                #[trigger] cell(square_by(32)(w), c, k, b),
            )
        &&& forall|k: int, p: int|
            0 <= k < g && 0 <= p < g ==> is_small_term(
                #[trigger] cell(few_by(words, (r, g))(w), c, t, k),
                #[trigger] cell(square_by(g)(w), c, k, p),
            )
        &&& forall|j: int, k: int, x: int|
            0 <= j < m && 0 <= k < g && 0 <= x < 34 ==> is_small_term(
                #[trigger] deep(passed_by(words, (r, g, m))(w), c, t, j, k),
                #[trigger] deep(adds_by(words, (r, g))(w), c, t, k, x),
            )
    } by {
        let taken = taken_by(words, (r, g), w, (c, t));
        assert forall|p: int, k: int, b: int|
            0 <= p < g && 0 <= k < 32 && 0 <= b < 32 implies is_small_term(
            #[trigger] deep(ones_by(words, (r, g))(w), c, t, p, k),
            #[trigger] cell(square_by(32)(w), c, k, b),
        ) by {
            lemma_one(words, (r, g), w, (c, t, p, k));
            lemma_square(32, w, c, k, b);
            lemma_small(
                if taken(32 * p + k) {
                    1
                } else {
                    0
                },
                k <= b,
            );
        }
        assert forall|k: int, p: int| 0 <= k < g && 0 <= p < g implies is_small_term(
            #[trigger] cell(few_by(words, (r, g))(w), c, t, k),
            #[trigger] cell(square_by(g)(w), c, k, p),
        ) by {
            lemma_per(words, (r, g), w, (c, t, k));
            lemma_square(g, w, c, k, p);
            lemma_few_on_a_page(taken, g as int, k, 0);
            lemma_small(on_page(taken, k), k <= p);
        }
        assert forall|j: int, k: int, x: int|
            0 <= j < m && 0 <= k < g && 0 <= x < 34 implies is_small_term(
            #[trigger] deep(passed_by(words, (r, g, m))(w), c, t, j, k),
            #[trigger] deep(adds_by(words, (r, g))(w), c, t, k, x),
        ) by {
            lemma_passed(words, (r, g, m), w, (c, t, j, k));
            lemma_adds(words, (r, g), w, (c, t, k, x));
            let b = if x < 32 {
                x
            } else {
                0
            };
            lemma_few_on_a_page(taken, g as int, k, b);
            lemma_few_on_a_page(taken, g as int, k + 1, b);
            lemma_small(added(taken, g as int, x, k), k < pages_passed(taken, j, g as int));
        }
    }
}

// ---------------------------------------------------------------- The list
/// **The calls of `listed` list the taken entries**, and count exactly.
pub(crate) proof fn lemma_listed(words: HloMeaning, (r, g, m): (u64, u64, u64))
    requires
        2 <= g <= 0x8000 && m <= 0x10_0000,
    ensures
        lists_the_taken((words, listed_by(words, (r, g, m))), (r, g, m)),
        counts_are_exact(words, (r, g, m)),
{
    lemma_exact(words, (r, g, m));
    reveal(lists_the_taken);
    let places = listed_by(words, (r, g, m));
    assert forall|w: RunStart, c: int, t: int|
        w.exact && 0 <= t < r && (forall|p: int|
            0 <= p < g ==> (#[trigger] place_at(words(w), c, t, p)) is Int) && set_int_range(
            0,
            g * 32,
        ).filter(|k: int| is_taken(opened_by(words, r, g)(w), c, t, k)).len()
            <= m implies #[trigger] row_is_listed(
        opened_by(words, r, g)(w),
        places(w),
        (c, t),
        (g * 32, m as int),
    ) by {
        let on = opened_by(words, r, g)(w);
        lemma_row_of_truths(words, (r, g), w, (c, t));
        lemma_count_members(|k: int| is_taken(on, c, t, k), g * 32);
        assert forall|j: int| 0 <= j < m implies (#[trigger] place_at(places(w), c, t, j)) is Int
            && is_place(
            |k: int| is_taken(on, c, t, k),
            g * 32,
            j,
            place_at(places(w), c, t, j)->Int_0,
        ) by {
            lemma_placed(words, (r, g, m), w, (c, t, j));
        }
        lemma_row_listed(on, places(w), (c, t), (g * 32, m as int));
    }
}

} // verus!
