//! **A choice as truths, 32 to a word** (`emit::chosen`): a cut that knows its keys as numbers of
//! f32 takes what the operator calls taken (`lemma_cut_takes`); and a word is the sum of `2^i`
//! over the places `i` of a page that are true (`lemma_word`).
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Element, Fold, Order};
#[cfg(verus_keep_ghost)]
use crate::meaning::{drawn::*, means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    fronts::{lines::*, sums::*, *},
    indices::lemma_two,
    moves::lemma_three,
    rows::cell,
};
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_last, sum_range};
#[cfg(verus_keep_ghost)]
use coral_op_dense::choice_in_parts::{is_taken, counted::lemma_counted_before};
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::drawn::{one_each_token, sum_among};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{div_mod::*, mul::*, power2::*};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- From the cut to what is taken
/// **A front in which each place counts 1 takes what the operator calls taken**: the row has the
/// scores `t`, `seen` says which places there are, and less than `k` stand before a taken one. How
/// the row came together, on one chip or on all, is not asked.
pub(crate) proof fn lemma_cut_takes(
    (t, seen): (Tensor, spec_fn(int) -> bool),
    (keys, among, ones): (Seq<HloNum>, Seq<HloNum>, Seq<HloNum>),
    k: nat,
    q: int,
)
    requires
        keys.len() == t.len() && among.len() == t.len() && ones.len() == t.len(),
        1 <= t.len() <= 0x10_0000 && 0 <= q < t.len(),
        forall|x: int|
            0 <= x < t.len() ==> #[trigger] keys[x] == HloNum::Ranked(Element::F32, t[x]),
        forall|x: int| 0 <= x < t.len() ==> #[trigger] among[x] == truth(seen(x)),
        forall|x: int| 0 <= x < t.len() ==> #[trigger] ones[x] == HloNum::Int(1),
    ensures
        in_front_at(32, Element::I32, (keys, among, ones), HloNum::Int(k as int), q) == truth(
            is_taken(t, seen, k, q),
        ),
{
    let row = RankedRow {
        l: t,
        among: seen,
        measure: one_each_token(),
        of: Element::F32,
        bits: 32,
    };
    let n = t.len() as int;
    assert(lists_are(row, keys, among, ones)) by {
        reveal(lists_are);
    }
    assert(can_be_cut(row, range(Element::I32).1)) by {
        reveal(can_be_cut);
        assert forall|x: int| 0 <= x < n implies #[trigger] (row.measure)(x) * n <= range(
            Element::I32,
        ).1 by {
            assert(1 * n == n);
        }
    }
    lemma_has_front(row, Element::I32, keys, among, ones);
    lemma_sum_ahead(row, keys, among, ones, q, n);
    lemma_counted_before(t, seen, k, q);
    assert(among[q] == truth(seen(q)));
    reveal(in_front_at);
}

// ---------------------------------------------------------------- A word
/// `2^i` for each `i`.
pub(crate) open spec fn worth_of_bit() -> spec_fn(int) -> int {
    |i: int| pow2(i as nat) as int
}

/// The calls of `bit_of_each`: `2^i` at place `i` of the last of three dimensions.
pub(crate) open spec fn bits_by(rows: u64, pages: u64) -> HloMeaning {
    let line = short_of(Element::U32, 32);
    let down = means::binary(
        BinaryOperation::Subtract,
        same_everywhere(31, line),
        means::iota(0, line),
        line,
    );
    let bit = means::binary(
        BinaryOperation::ShiftRightLogical,
        same_everywhere(0x8000_0000, line),
        down,
        line,
    );
    means::broadcast(seq![2usize], bit, deep_of(Element::U32, rows, pages, 32))
}

/// The words of the truths `on`, `[rows, 32 pages]`: one for each page.
pub(crate) open spec fn words_by(on: HloMeaning, rows: u64, pages: u64) -> HloMeaning {
    let to = deep_of(Element::U32, rows, pages, 32);
    let on = means::reshape(on, deep_of(Element::Bool, rows, pages, 32));
    let worth = means::select(on, bits_by(rows, pages), same_everywhere(0, to), to);
    means::reduce(Fold::Add, seq![2usize], worth, long_of(Element::U32, rows, pages))
}

/// The highest bit, moved down, is bit `i`.
proof fn lemma_shifted(i: int)
    requires
        0 <= i < 32,
    ensures
        0x8000_0000int / (pow2((31 - i) as nat) as int) == pow2(i as nat),
        1 <= pow2(i as nat) <= 0x8000_0000,
{
    let (a, b) = (pow2(i as nat) as int, pow2((31 - i) as nat) as int);
    lemma2_to64();
    lemma_pow2_adds(i as nat, (31 - i) as nat);
    lemma_pow2_pos(i as nat);
    lemma_pow2_pos((31 - i) as nat);
    lemma_div_by_multiple(a, b);
    lemma_mul_inequality(1, b, a);
    lemma_mul_is_commutative(a, b);
}

/// The bit at its place.
pub(crate) proof fn lemma_bit(
    rows: u64,
    pages: u64,
    w: RunStart,
    (c, r, g, i): (int, int, int, int),
)
    requires
        0 <= i < 32,
    ensures
        deep(bits_by(rows, pages)(w), c, r, g, i) == HloNum::Int(pow2(i as nat) as int),
{
    let line = short_of(Element::U32, 32);
    let at = seq![i];
    lemma_shifted(i);
    assert((same_everywhere(31, line)(w).at)(c, at) == HloNum::Int(31) && (same_everywhere(
        0x8000_0000,
        line,
    )(w).at)(c, at) == HloNum::Int(0x8000_0000)) by {
        reveal(number);
    }
    assert((means::iota(0, line)(w).at)(c, at) == HloNum::Int(i)) by {
        reveal(converted);
    }
    assert(two(BinaryOperation::Subtract, Element::U32, HloNum::Int(31), HloNum::Int(i))
        == HloNum::Int(31 - i)) by {
        reveal(two);
        reveal(two_integers);
    }
    assert(two(
        BinaryOperation::ShiftRightLogical,
        Element::U32,
        HloNum::Int(0x8000_0000),
        HloNum::Int(31 - i),
    ) == HloNum::Int(pow2(i as nat) as int)) by {
        reveal(two);
        reveal(two_integers);
    }
    let ix = seq![r, g, i];
    assert(Seq::new(1, |d: int| ix[seq![2usize][d] as int]) =~= at);
}

/// Some of the first `n` bits are less than the next one.
proof fn lemma_bits_fit(p: spec_fn(int) -> bool, n: int)
    requires
        0 <= n,
    ensures
        0 <= sum_among(p, worth_of_bit(), n) < pow2(n as nat),
    decreases n,
{
    lemma2_to64();
    if n > 0 {
        lemma_bits_fit(p, n - 1);
        lemma_pow2_unfold(n as nat);
        lemma_pow2_pos((n - 1) as nat);
    }
}

/// **A word is the sum of the bits that are true.**
pub(crate) proof fn lemma_word(
    on: HloMeaning,
    (rows, pages): (u64, u64),
    w: RunStart,
    (c, r, g): (int, int, int),
    p: spec_fn(int) -> bool,
)
    requires
        0 <= r < rows && 0 <= g < pages && pages * 32 <= u64::MAX,
        on(w).ty == long_of(Element::Bool, rows, (pages * 32) as u64),
        forall|i: int| 0 <= i < 32 ==> #[trigger] cell(on(w), c, r, g * 32 + i) == truth(p(i)),
    ensures
        cell(words_by(on, rows, pages)(w), c, r, g) == HloNum::Int(
            sum_among(p, worth_of_bit(), 32),
        ),
        words_by(on, rows, pages)(w).ty == long_of(Element::U32, rows, pages),
{
    let to = deep_of(Element::U32, rows, pages, 32);
    let deep_on = means::reshape(on, deep_of(Element::Bool, rows, pages, 32));
    let worth = means::select(deep_on, bits_by(rows, pages), same_everywhere(0, to), to);
    let f = |i: int| deep(worth(w), c, r, g, i);
    assert forall|i: int| 0 <= i < 32 implies #[trigger] f(i) == HloNum::Int(
        if p(i) {
            worth_of_bit()(i)
        } else {
            0
        },
    ) by {
        lemma_three(rows, pages, 32, r, g, i);
        lemma_two(rows, (pages * 32) as u64, r, g * 32 + i);
        assert(cell(on(w), c, r, g * 32 + i) == truth(p(i)));
        assert(deep(deep_on(w), c, r, g, i) == truth(p(i)));
        lemma_bit(rows, pages, w, (c, r, g, i));
        assert(deep(same_everywhere(0, to)(w), c, r, g, i) == HloNum::Int(0)) by {
            reveal(number);
        }
        reveal(select);
    }
    assert forall|i: int| 0 <= i < 32 implies 0 <= #[trigger] worth_of_bit()(i) by {
        lemma_pow2_pos(i as nat);
    }
    lemma_bits_fit(p, 32);
    lemma2_to64();
    lemma_folded_ints(Element::U32, f, p, worth_of_bit(), 32);
    assert(worth(w).ty == to) by {
        reveal(select);
    }
    lemma_last_added(worth, long_of(Element::U32, rows, pages), (rows, pages, 32), w, (c, r, g));
    reveal(reduce);
}

/// The sum as the operator's crate writes it, over the reals.
pub(crate) proof fn lemma_word_in_reals(p: spec_fn(int) -> bool, f: spec_fn(int) -> real, n: int)
    requires
        0 <= n,
        forall|i: int|
            0 <= i < n ==> #[trigger] f(i) == if p(i) {
                pow2(i as nat) as real
            } else {
                0real
            },
    ensures
        sum_range(f, 0, n) == sum_among(p, worth_of_bit(), n) as real,
    decreases n,
{
    if n > 0 {
        lemma_word_in_reals(p, f, n - 1);
        lemma_sum_range_last(f, 0, n);
        assert(f(n - 1) == if p(n - 1) {
            pow2((n - 1) as nat) as real
        } else {
            0real
        });
    } else {
        reveal_with_fuel(sum_range, 1);
    }
}

// ---------------------------------------------------------------- And back
/// The calls of `opened`: one truth for each bit of the words `[rows, pages]`.
// verus-lint: allow(no-new-open-spec): what a call of the builder promises, which the operator's proof unfolds
pub open(crate) spec fn opened_by(words: HloMeaning, rows: u64, pages: u64) -> HloMeaning {
    let to = deep_of(Element::U32, rows, pages, 32);
    let its = means::binary(
        BinaryOperation::And,
        means::broadcast(seq![0usize, 1usize], words, to),
        bits_by(rows, pages),
        to,
    );
    let on = means::compare(
        Order::Ne,
        its,
        same_everywhere(0, to),
        deep_of(Element::Bool, rows, pages, 32),
    );
    means::reshape(on, long_of(Element::Bool, rows, (pages * 32) as u64))
}

/// A word and a bit have that bit in common where the word has it.
proof fn lemma_one_bit(x: int, i: int)
    requires
        0 <= x < 0x1_0000_0000 && 0 <= i < 32,
    ensures
        (x as u64 & pow2(i as nat) as u64) < 0x1_0000_0000,
        ((x as u64 & pow2(i as nat) as u64) != 0) == (x / (pow2(i as nat) as int) % 2 == 1),
{
    let (y, k) = (x as u64, i as u64);
    lemma_shifted(i);
    vstd::bits::lemma_u64_shr_is_div(y, k);
    vstd::bits::lemma_u64_shl_is_mul(1, k);
    lemma_mul_basics(pow2(i as nat) as int);
    let bit = pow2(i as nat) as u64;
    assert(1u64 << k == bit);
    assert((y & (1u64 << k)) < 0x1_0000_0000 && ((y & (1u64 << k)) != 0) == ((y >> k) % 2 == 1))
        by (bit_vector)
        requires
            y < 0x1_0000_0000,
            k < 32,
    ;
}

/// **Place `32 g + i` is true where word `g` has bit `i`.**
pub(crate) proof fn lemma_opened(
    words: HloMeaning,
    (rows, pages): (u64, u64),
    w: RunStart,
    (c, r, g, i): (int, int, int, int),
    x: int,
)
    requires
        0 <= r < rows && 0 <= g < pages && 0 <= i < 32 && pages * 32 <= u64::MAX,
        cell(words(w), c, r, g) == HloNum::Int(x) && 0 <= x < 0x1_0000_0000,
    ensures
        cell(opened_by(words, rows, pages)(w), c, r, g * 32 + i) == truth(
            x / (pow2(i as nat) as int) % 2 == 1,
        ),
{
    let to = deep_of(Element::U32, rows, pages, 32);
    let spread = means::broadcast(seq![0usize, 1usize], words, to);
    let its = means::binary(BinaryOperation::And, spread, bits_by(rows, pages), to);
    let on = means::compare(
        Order::Ne,
        its,
        same_everywhere(0, to),
        deep_of(Element::Bool, rows, pages, 32),
    );
    let bit = pow2(i as nat) as int;
    lemma_spread(words, to, w, (c, r, g, i));
    lemma_bit(rows, pages, w, (c, r, g, i));
    lemma_shifted(i);
    lemma_one_bit(x, i);
    let both = (x as u64 & bit as u64) as int;
    assert(two(BinaryOperation::And, Element::U32, HloNum::Int(x), HloNum::Int(bit)) == HloNum::Int(
        both,
    )) by {
        reveal(two);
        reveal(two_integers);
        lemma_small_mod(x as nat, 0x1_0000_0000);
        lemma_small_mod(bit as nat, 0x1_0000_0000);
    }
    assert(deep(same_everywhere(0, to)(w), c, r, g, i) == HloNum::Int(0)) by {
        reveal(number);
    }
    assert(deep(on(w), c, r, g, i) == truth(both != 0)) by {
        reveal(compared);
    }
    lemma_three(rows, pages, 32, r, g, i);
}

} // verus!
