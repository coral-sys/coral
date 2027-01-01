//! **The first of the largest logits where each chip has a part of the row**
//! (`emit::dense::greedy`): each chip finds the largest of its own words and the first word that
//! has it; the largest of these is the row's, and the lowest word among the chips that have it is
//! the row's first.
//!
//! Chips behind one another have words behind one another. So of the chips that have the row's
//! largest the first has the lowest word, and what stands before that word is smaller, on its chip
//! and on those before.
#[cfg(verus_keep_ghost)]
use crate::builder::chips::part_of;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, BinaryOperation, Element, Fold, Number, Order, Ty};
#[cfg(verus_keep_ghost)]
use crate::layout::Cut;
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    elements::same_numbers, greedy::*, indices::*, joins::parts_known, rows::*, shared_rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_math::index::lemma_index_digits;
#[cfg(verus_keep_ghost)]
use coral_op_dense::sample::{first_max, lemma_first_max_is};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Tensor;
use vstd::prelude::*;

verus! {

/// **On every chip each row's token is the first of the largest logits of all parts.** `size`: the
/// parts, one a chip, the rows and the words of a part.
#[verifier::opaque]
pub(crate) open spec fn first_of_parts(
    out: HloMeaning,
    x: HloMeaning,
    size: (u64, u64, u64),
) -> bool {
    forall|w: RunStart, c: int, r: int|
        w.exact && w.chips == size.0 && 0 <= c < size.0 && 0 <= r < size.1 && parts_known(x, w, r)
            ==> #[trigger] cell(out(w), c, r, 0) == HloNum::Int(
            first_max(row_of_parts(x, w, size.2 as int, r), (size.0 * size.2) as nat) as int,
        )
}

/// The same where each chip has whole rows of `n` logits.
#[verifier::opaque]
pub(crate) open spec fn first_of_rows(out: HloMeaning, x: HloMeaning, rows: u64, n: u64) -> bool {
    forall|w: RunStart, c: int, r: int|
        w.exact && 0 <= r < rows && is_row(x(w), c, r) ==> #[trigger] cell(out(w), c, r, 0)
            == HloNum::Int(first_max(row_of(x(w), c, r), n as nat) as int)
}

// ---------------------------------------------------------------- One number a chip
/// What the chips have of `x`, `[rows]`, beside each other: `[rows, parts]`.
pub(crate) open spec fn beside(x: HloMeaning, e: Element, rows: u64, parts: u64) -> HloMeaning {
    means::all_gather(
        Cut { axis: 1, parts },
        means::reshape(x, Ty { element: e, shape: seq![rows, 1] }),
        Ty { element: e, shape: seq![rows, parts] },
    )
}

/// Number `p` of row `r` is what chip `p` has.
proof fn lemma_beside(x: HloMeaning, e: Element, size: (u64, u64), w: RunStart, at: (int, int, int))
    requires
        w.exact && w.chips == size.1 && size.1 > 0,
        x(w).ty.shape == seq![size.0],
        0 <= at.1 < size.0,
        0 <= at.2 < size.1,
    ensures
        cell(beside(x, e, size.0, size.1)(w), at.0, at.1, at.2) == (x(w).at)(at.2, seq![at.1]),
{
    let ((rows, parts), (c, r, p)) = (size, at);
    lemma_holds_own(parts as int, c, p);
    lemma_two(rows, 1, r, 0);
    lemma_flat_one(rows, r);
    vstd::arithmetic::div_mod::lemma_div_by_multiple(p, 1);
    assert(p / 1 == p && p % 1 == 0);
    assert(seq![r, p].update(1, 0) =~= seq![r, 0]);
    reveal(all_gather);
}

/// The type of what lies beside each other.
proof fn lemma_beside_type(x: HloMeaning, e: Element, rows: u64, parts: u64, w: RunStart)
    ensures
        beside(x, e, rows, parts)(w).ty == (Ty { element: e, shape: seq![rows, parts] }),
{
    reveal(all_gather);
}

/// **The fold by the minimum where one is the least of those behind it, and all before it are
/// `big`.**
proof fn lemma_folded_least(g: spec_fn(int) -> HloNum, q: int, big: int, m: int)
    requires
        0 <= q,
        1 <= m,
        g(q) is Int && g(q)->Int_0 < big,
        forall|p: int| 0 <= p < q ==> #[trigger] g(p) == HloNum::Int(big),
        forall|p: int| q < p < m ==> (#[trigger] g(p)) is Int && g(p)->Int_0 >= g(q)->Int_0,
    ensures
        folded(Fold::Minimum, Element::I32, g, m) == if m <= q {
            HloNum::Int(big)
        } else {
            g(q)
        },
    decreases m,
{
    if m > 1 {
        lemma_folded_least(g, q, big, m - 1);
        reveal(two);
        reveal(two_integers);
        let p = m - 1;
        assert(p < q ==> g(p) == HloNum::Int(big));
        assert(q < p ==> g(p) is Int && g(p)->Int_0 >= g(q)->Int_0);
    } else {
        assert(0 < q ==> g(0) == HloNum::Int(big));
    }
}

// ---------------------------------------------------------------- The row's first
/// What each chip found: the first word of its largest, and that largest.
pub(crate) open spec fn found_of(ls: spec_fn(int) -> Tensor, own: int, p: int) -> (int, real) {
    let t = first_max(ls(p), own as nat) as int;
    (t, ls(p)[t])
}

/// **The first of the largest over all parts**, by the first chip `q` whose largest is the row's.
proof fn lemma_first_over_parts(ls: spec_fn(int) -> Tensor, whole: Tensor, size: (int, int), q: int)
    requires
        0 < size.1 && 0 <= q < size.0,
        whole.len() == size.0 * size.1,
        forall|p: int| 0 <= p < size.0 ==> (#[trigger] ls(p)).len() == size.1,
        forall|p: int|
            0 <= p < size.0 ==> is_first_largest(
                #[trigger] ls(p),
                size.1,
                found_of(ls, size.1, p).0,
            ),
        forall|p: int|
            0 <= p < size.0 ==> #[trigger] found_of(ls, size.1, p).1 <= found_of(ls, size.1, q).1,
        forall|p: int|
            0 <= p < q ==> #[trigger] found_of(ls, size.1, p).1 < found_of(ls, size.1, q).1,
        forall|e: int| 0 <= e < whole.len() ==> #[trigger] whole[e] == ls(e / size.1)[e % size.1],
    ensures
        0 <= q * size.1 + found_of(ls, size.1, q).0 < whole.len(),
        first_max(whole, whole.len()) == q * size.1 + found_of(ls, size.1, q).0,
{
    let (parts, own) = size;
    let (t, most) = found_of(ls, own, q);
    let at = q * own + t;
    coral_math::index::lemma_digits(q as nat, parts as nat, t as nat, own as nat);
    assert(ls(q).len() == own);
    assert(at / own == q && at % own == t) by {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(at, own, q, t);
    }
    assert(whole[at] == most);
    assert forall|e: int| 0 <= e < whole.len() implies #[trigger] whole[e] <= whole[at] by {
        lemma_index_digits(e as nat, parts as nat, own as nat);
        let p = e / own;
        assert(ls(p).len() == own && found_of(ls, own, p).1 <= most);
        assert(ls(p)[e % own] <= ls(p)[found_of(ls, own, p).0]);
    }
    assert forall|e: int| 0 <= e < at implies #[trigger] whole[e] < whole[at] by {
        lemma_index_digits(e as nat, parts as nat, own as nat);
        let p = e / own;
        assert(ls(p).len() == own);
        if p > q {
            vstd::arithmetic::mul::lemma_mul_inequality(q + 1, p, own);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(own, q, 1);
            assert(false);
        }
        if p < q {
            assert(found_of(ls, own, p).1 < most);
            assert(ls(p)[e % own] <= ls(p)[found_of(ls, own, p).0]);
        } else {
            assert(e % own < t);
        }
    }
    lemma_first_max_is(whole, whole.len(), at as nat);
}

// ---------------------------------------------------------------- The calls
/// The values that the last fold takes: each chip's word in the row, its largest logit, and whether
/// one of its logits is no number. `[rows]` each.
pub ghost struct ChipFinds {
    /// The first word of the chip's largest logit, in its own part.
    pub word: HloMeaning,
    /// That logit, in f32.
    pub largest: HloMeaning,
    /// The same in the logits' format.
    pub said: HloMeaning,
    /// Whether one of its logits is no number.
    pub broken: HloMeaning,
}

/// The word's number in the whole row.
pub(crate) open spec fn word_in_row(word: HloMeaning, rows: u64, own: u64) -> HloMeaning {
    let (one, ints) = (
        Ty { element: Element::I32, shape: Seq::empty() },
        Ty { element: Element::I32, shape: seq![rows] },
    );
    let before = means::binary(
        BinaryOperation::Multiply,
        part_of(1),
        means::constant(Number::Int(own as i64), one),
        one,
    );
    means::binary(BinaryOperation::Add, word, means::broadcast(Seq::empty(), before, ints), ints)
}

/// The lowest word among the chips that have the largest.
pub(crate) open spec fn lowest_word(v: ChipFinds, e: Element, size: (u64, u64, u64)) -> HloMeaning {
    let (parts, rows, own) = size;
    lowest_by(
        beside(v.said, e, rows, parts),
        beside(word_in_row(v.word, rows, own), Element::I32, rows, parts),
        e,
        size,
    )
}

/// The calls that find it, from what all chips have beside each other.
pub(crate) open spec fn lowest_by(
    largest: HloMeaning,
    words: HloMeaning,
    e: Element,
    size: (u64, u64, u64),
) -> HloMeaning {
    let (parts, rows, own) = size;
    means::reduce(
        Fold::Minimum,
        seq![1usize],
        kept_by(largest, words, e, size),
        Ty { element: Element::I32, shape: seq![rows] },
    )
}

/// What the last fold takes: the word of a chip that has the row's largest, and of another one the
/// number behind the last word.
pub(crate) open spec fn kept_by(
    largest: HloMeaning,
    words: HloMeaning,
    e: Element,
    size: (u64, u64, u64),
) -> HloMeaning {
    let (parts, rows, own) = size;
    let (of, ints) = (
        Ty { element: e, shape: seq![rows, parts] },
        Ty { element: Element::I32, shape: seq![rows, parts] },
    );
    let most = means::reduce(
        Fold::Maximum,
        seq![1usize],
        largest,
        Ty { element: e, shape: seq![rows] },
    );
    let is_largest = means::compare(
        Order::Eq,
        largest,
        means::broadcast(seq![0usize], most, of),
        Ty { element: Element::Bool, shape: seq![rows, parts] },
    );
    means::select(is_largest, words, means::constant(Number::Int((parts * own) as i64), ints), ints)
}

/// One of them: chip `at.2` has the logit `has` and the word `word`, and the row's largest is
/// `most`.
proof fn lemma_kept_word(
    (largest, words): (HloMeaning, HloMeaning),
    e: Element,
    size: (u64, u64, u64),
    w: RunStart,
    at: (int, int, int),
    (has, most): (real, real),
    word: int,
)
    requires
        w.exact && size.0 * size.2 <= i32::MAX,
        cell(largest(w), at.0, at.1, at.2) == HloNum::Real(has),
        cell(words(w), at.0, at.1, at.2) == HloNum::Int(word),
        (means::reduce(
            Fold::Maximum,
            seq![1usize],
            largest,
            Ty { element: e, shape: seq![size.1] },
        )(w).at)(at.0, seq![at.1]) == HloNum::Real(most),
    ensures
        cell(kept_by(largest, words, e, size)(w), at.0, at.1, at.2) == HloNum::Int(
            if has == most {
                word
            } else {
                size.0 * size.2
            },
        ),
{
    let ((c, r, p), (parts, rows, own)) = (at, size);
    let short = Ty { element: e, shape: seq![rows] };
    let of = Ty { element: e, shape: seq![rows, parts] };
    let all = means::broadcast(
        seq![0usize],
        means::reduce(Fold::Maximum, seq![1usize], largest, short),
        of,
    );
    assert(Seq::new(1, |d: int| seq![r, p][seq![0usize][d] as int]) =~= seq![r]);
    assert(cell(all(w), c, r, p) == HloNum::Real(most));
    vstd::arithmetic::mul::lemma_mul_nonnegative(parts as int, own as int);
    reveal(compared);
    reveal(select);
    reveal(number);
}

/// Whether some chip has a logit that is no number.
pub(crate) open spec fn some_broken(broken: HloMeaning, rows: u64, parts: u64) -> HloMeaning {
    let (ints, bools) = (
        Ty { element: Element::I32, shape: seq![rows] },
        Ty { element: Element::Bool, shape: seq![rows] },
    );
    let marks = beside(means::convert(broken, ints), Element::I32, rows, parts);
    means::compare(
        Order::Eq,
        means::reduce(Fold::Maximum, seq![1usize], marks, ints),
        means::constant(Number::Int(1), ints),
        bools,
    )
}

/// What each chip finds is right, of the logits `x` in f32.
pub(crate) open spec fn finds(v: ChipFinds, x: HloMeaning, e: Element, rows: u64) -> bool {
    &&& float_format(e)
    &&& finds_first(v.word, x) && has_largest(v.largest, x) && same_numbers(v.said, v.largest)
    &&& tells_none(v.broken, x)
    &&& typed_as(v.word, Ty { element: Element::I32, shape: seq![rows] })
    &&& typed_as(v.largest, Ty { element: Element::F32, shape: seq![rows] })
    &&& typed_as(v.said, Ty { element: e, shape: seq![rows] })
    &&& typed_as(v.broken, Ty { element: Element::Bool, shape: seq![rows] })
}

/// What the chips found, where the two values behind it are made of something that is right.
pub(crate) proof fn lemma_which_finds(
    x: HloMeaning,
    (lowest, some): (HloMeaning, HloMeaning),
    e: Element,
    size: (u64, u64, u64),
) -> (v: ChipFinds)
    requires
        exists|v: ChipFinds| #[trigger]
            finds(v, x, e, size.1) && lowest == lowest_word(v, e, size) && some == some_broken(
                v.broken,
                size.1,
                size.0,
            ),
    ensures
        finds(v, x, e, size.1),
        lowest == lowest_word(v, e, size) && some == some_broken(v.broken, size.1, size.0),
{
    choose|v: ChipFinds| #[trigger]
        finds(v, x, e, size.1) && lowest == lowest_word(v, e, size) && some == some_broken(
            v.broken,
            size.1,
            size.0,
        )
}

/// **No chip has one**, where all parts are numbers.
pub(crate) proof fn lemma_some_broken(
    v: ChipFinds,
    x: HloMeaning,
    e: Element,
    size: (u64, u64),
    w: RunStart,
    at: (int, int),
)
    requires
        finds(v, x, e, size.0),
        w.exact && w.chips == size.1 && size.1 > 0,
        0 <= at.1 < size.0,
        parts_known(x, w, at.1),
    ensures
        (some_broken(v.broken, size.0, size.1)(w).at)(at.0, seq![at.1]) == HloNum::Int(0),
{
    let ((rows, parts), (c, r)) = (size, at);
    let ints = Ty { element: Element::I32, shape: seq![rows] };
    let marked = means::convert(v.broken, ints);
    let marks = beside(marked, Element::I32, rows, parts);
    let g = |p: int| cell(marks(w), c, r, p);
    assert forall|p: int| 0 <= p < parts implies #[trigger] g(p) == HloNum::Int(0) by {
        lemma_beside(marked, Element::I32, (rows, parts), w, (c, r, p));
        assert(is_row(x(w), p, r)) by {
            reveal(parts_known);
        }
        reveal(tells_none);
        reveal(converted);
    }
    lemma_beside_type(marked, Element::I32, rows, parts, w);
    lemma_row_folded(Fold::Maximum, marks, ints, (rows, parts), w, (c, r));
    lemma_folded_zeros(g, parts as int);
    reveal(number);
    reveal(compared);
}

/// The fold by the maximum of zeros is 0.
proof fn lemma_folded_zeros(g: spec_fn(int) -> HloNum, n: int)
    requires
        1 <= n,
        forall|k: int| 0 <= k < n ==> #[trigger] g(k) == HloNum::Int(0),
    ensures
        folded(Fold::Maximum, Element::I32, g, n) == HloNum::Int(0),
    decreases n,
{
    assert(g(n - 1) == HloNum::Int(0));
    if n > 1 {
        lemma_folded_zeros(g, n - 1);
        reveal(two);
        reveal(two_integers);
    }
}

/// The product and the sum of two i32 numbers, each where an i32 has it.
proof fn lemma_in_i32(a: int, b: int)
    ensures
        0 <= a * b <= i32::MAX ==> two(
            BinaryOperation::Multiply,
            Element::I32,
            HloNum::Int(a),
            HloNum::Int(b),
        ) == HloNum::Int(a * b),
        0 <= a + b <= i32::MAX ==> two(
            BinaryOperation::Add,
            Element::I32,
            HloNum::Int(a),
            HloNum::Int(b),
        ) == HloNum::Int(a + b),
{
    reveal(two);
    reveal(two_integers);
}

/// The word that chip `p` hands on.
proof fn lemma_word_in_row(
    word: HloMeaning,
    size: (u64, u64, u64),
    w: RunStart,
    at: (int, int),
    t: int,
)
    requires
        0 <= at.0 < size.0 <= i32::MAX,
        0 <= t < size.2,
        size.0 * size.2 <= i32::MAX,
        (word(w).at)(at.0, seq![at.1]) == HloNum::Int(t),
    ensures
        (word_in_row(word, size.1, size.2)(w).at)(at.0, seq![at.1]) == HloNum::Int(
            at.0 * size.2 + t,
        ),
{
    let ((parts, rows, own), (p, r)) = (size, at);
    coral_math::index::lemma_digits(p as nat, parts as nat, t as nat, own as nat);
    vstd::arithmetic::mul::lemma_mul_nonnegative(p, own as int);
    vstd::arithmetic::mul::lemma_mul_ordering(parts as int, own as int);
    let none = Seq::new(0nat, |d: int| seq![r][Seq::<usize>::empty()[d] as int]);
    lemma_part_number(w, p, none);
    let one = Ty { element: Element::I32, shape: Seq::<u64>::empty() };
    let count = means::constant(Number::Int(own as i64), one);
    let before = means::binary(BinaryOperation::Multiply, part_of(1), count, one);
    assert((before(w).at)(p, none) == HloNum::Int(p * own)) by {
        reveal(number);
        lemma_in_i32(p, own as int);
    }
    lemma_in_i32(t, p * own);
}

/// The row's first largest, by the first chip `q` whose largest, one of `most_of`, is the row's.
proof fn lemma_first_of_the_row(
    x: HloMeaning,
    w: RunStart,
    size: (u64, u64, u64),
    r: int,
    ls: spec_fn(int) -> Tensor,
    (most_of, q): (Tensor, int),
)
    requires
        w.chips == size.0 && 0 < size.2 && most_of.len() == size.0,
        x(w).ty.shape == seq![size.1, size.2],
        is_first_largest(most_of, size.0 as int, q),
        forall|p: int| #[trigger] ls(p) == row_of(x(w), p, r),
        forall|p: int|
            0 <= p < size.0 ==> (#[trigger] ls(p)).len() == size.2 && is_first_largest(
                ls(p),
                size.2 as int,
                found_of(ls, size.2 as int, p).0,
            ) && most_of[p] == found_of(ls, size.2 as int, p).1,
    ensures
        first_max(row_of_parts(x, w, size.2 as int, r), (size.0 * size.2) as nat) == q * size.2
            + found_of(ls, size.2 as int, q).0,
{
    let (parts, rows, own) = size;
    assert forall|p: int| 0 <= p < parts implies #[trigger] most_of[p] == found_of(
        ls,
        own as int,
        p,
    ).1 by {
        assert(ls(p).len() == own);
    }
    vstd::arithmetic::mul::lemma_mul_nonnegative(parts as int, own as int);
    let whole = row_of_parts(x, w, own as int, r);
    assert forall|k: int| 0 <= k < whole.len() implies #[trigger] whole[k] == ls(k / own as int)[k
        % own as int] by {
        lemma_index_digits(k as nat, parts as nat, own as nat);
        assert(ls(k / own as int).len() == own);
        reveal(row_of);
    }
    assert forall|p: int| 0 <= p < parts implies #[trigger] found_of(ls, own as int, p).1
        <= found_of(ls, own as int, q).1 by {
        assert(most_of[p] <= most_of[q]);
    }
    assert forall|p: int| 0 <= p < q implies #[trigger] found_of(ls, own as int, p).1 < found_of(
        ls,
        own as int,
        q,
    ).1 by {
        assert(most_of[p] < most_of[q]);
    }
    lemma_first_over_parts(ls, whole, (parts as int, own as int), q);
}

/// **The lowest word is the row's first largest**, one row on one chip.
pub(crate) proof fn lemma_lowest_word(
    v: ChipFinds,
    x: HloMeaning,
    e: Element,
    size: (u64, u64, u64),
    w: RunStart,
    at: (int, int),
)
    requires
        finds(v, x, e, size.1),
        w.exact && w.chips == size.0,
        0 < size.0 && 0 < size.2 && size.0 * size.2 <= i32::MAX,
        x(w).ty.element is F32 && x(w).ty.shape == seq![size.1, size.2],
        0 <= at.1 < size.1,
        parts_known(x, w, at.1),
    ensures
        (lowest_word(v, e, size)(w).at)(at.0, seq![at.1]) == HloNum::Int(
            first_max(row_of_parts(x, w, size.2 as int, at.1), (size.0 * size.2) as nat) as int,
        ),
{
    let ((parts, rows, own), (c, r)) = (size, at);
    vstd::arithmetic::mul::lemma_mul_ordering(parts as int, own as int);
    let ls = |p: int| row_of(x(w), p, r);
    let most_of = Seq::new(parts as nat, |p: int| found_of(ls, own as int, p).1);
    let short = Ty { element: e, shape: seq![rows] };
    let ints = Ty { element: Element::I32, shape: seq![rows, parts] };
    let in_row = word_in_row(v.word, rows, own);
    let (largest, words) = (
        beside(v.said, e, rows, parts),
        beside(in_row, Element::I32, rows, parts),
    );
    assert forall|p: int| 0 <= p < parts implies ({
        let f = found_of(ls, own as int, p);
        &&& (#[trigger] ls(p)).len() == own && is_first_largest(ls(p), own as int, f.0)
        &&& cell(largest(w), c, r, p) == HloNum::Real(f.1)
        &&& cell(words(w), c, r, p) == HloNum::Int(p * own + f.0)
    }) by {
        lemma_chip_found(v, x, e, size, w, (r, p));
        lemma_beside(v.said, e, (rows, parts), w, (c, r, p));
        lemma_beside(in_row, Element::I32, (rows, parts), w, (c, r, p));
    }
    let g = |p: int| cell(largest(w), c, r, p);
    assert forall|p: int| 0 <= p < parts implies #[trigger] g(p) == HloNum::Real(most_of[p]) by {
        assert(ls(p).len() == own);
    }
    let q = lemma_folded_largest(e, g, most_of, parts as int);
    lemma_beside_type(v.said, e, rows, parts, w);
    lemma_row_folded(Fold::Maximum, largest, short, (rows, parts), w, (c, r));
    let kept = kept_by(largest, words, e, size);
    let h = |p: int| cell(kept(w), c, r, p);
    assert forall|p: int| 0 <= p < parts implies #[trigger] h(p) == HloNum::Int(
        if most_of[p] == most_of[q] {
            p * own + found_of(ls, own as int, p).0
        } else {
            parts * own
        },
    ) by {
        assert(ls(p).len() == own && g(p) == HloNum::Real(most_of[p]));
        lemma_kept_word(
            (largest, words),
            e,
            size,
            w,
            (c, r, p),
            (most_of[p], most_of[q]),
            p * own + found_of(ls, own as int, p).0,
        );
    }
    lemma_words_grow(ls, (parts as int, own as int), most_of, q, h);
    lemma_folded_least(h, q, parts * own, parts as int);
    assert(kept(w).ty == ints) by {
        reveal(select);
    }
    lemma_row_folded(
        Fold::Minimum,
        kept,
        Ty { element: Element::I32, shape: seq![rows] },
        (rows, parts),
        w,
        (c, r),
    );
    lemma_first_of_the_row(x, w, size, r, ls, (most_of, q));
}

/// Behind the first chip that has the largest every word is higher, and before it none is kept.
proof fn lemma_words_grow(
    ls: spec_fn(int) -> Tensor,
    size: (int, int),
    most_of: Tensor,
    q: int,
    h: spec_fn(int) -> HloNum,
)
    requires
        0 < size.1 && 0 <= q < size.0,
        is_first_largest(most_of, size.0, q),
        forall|p: int| 0 <= p < size.0 ==> 0 <= (#[trigger] found_of(ls, size.1, p)).0 < size.1,
        forall|p: int|
            0 <= p < size.0 ==> #[trigger] h(p) == HloNum::Int(
                if most_of[p] == most_of[q] {
                    p * size.1 + found_of(ls, size.1, p).0
                } else {
                    size.0 * size.1
                },
            ),
    ensures
        h(q) is Int && h(q)->Int_0 < size.0 * size.1,
        forall|p: int| 0 <= p < q ==> #[trigger] h(p) == HloNum::Int(size.0 * size.1),
        forall|p: int| q < p < size.0 ==> (#[trigger] h(p)) is Int && h(p)->Int_0 >= h(q)->Int_0,
{
    let (parts, own) = size;
    let t = found_of(ls, own, q).0;
    coral_math::index::lemma_digits(q as nat, parts as nat, t as nat, own as nat);
    assert(h(q) == HloNum::Int(q * own + t));
    assert forall|p: int| 0 <= p < q implies #[trigger] h(p) == HloNum::Int(parts * own) by {
        assert(most_of[p] < most_of[q]);
    }
    assert forall|p: int| q < p < parts implies (#[trigger] h(p)) is Int && h(p)->Int_0 >= h(
        q,
    )->Int_0 by {
        assert(0 <= found_of(ls, own, p).0);
        vstd::arithmetic::mul::lemma_mul_inequality(q + 1, p, own);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(own, q, 1);
    }
}

/// What chip `p` hands on of row `r`.
proof fn lemma_chip_found(
    v: ChipFinds,
    x: HloMeaning,
    e: Element,
    size: (u64, u64, u64),
    w: RunStart,
    at: (int, int),
)
    requires
        finds(v, x, e, size.1),
        w.exact && w.chips == size.0,
        0 < size.0 <= i32::MAX && 0 < size.2 && size.0 * size.2 <= i32::MAX,
        x(w).ty.shape == seq![size.1, size.2],
        0 <= at.0 < size.1,
        0 <= at.1 < size.0,
        parts_known(x, w, at.0),
    ensures
        ({
            let (r, p) = at;
            let l = row_of(x(w), p, r);
            let t = first_max(l, size.2 as nat) as int;
            &&& l.len() == size.2 && is_first_largest(l, size.2 as int, t)
            &&& ((v.said)(w).at)(p, seq![r]) == HloNum::Real(l[t])
            &&& (word_in_row(v.word, size.1, size.2)(w).at)(p, seq![r]) == HloNum::Int(
                p * size.2 + t,
            )
            &&& (v.said)(w).ty.shape == seq![size.1]
            &&& word_in_row(v.word, size.1, size.2)(w).ty.shape == seq![size.1]
        }),
{
    let ((parts, rows, own), (r, p)) = (size, at);
    let l = row_of(x(w), p, r);
    assert(is_row(x(w), p, r)) by {
        reveal(parts_known);
    }
    assert(l.len() == own) by {
        reveal(row_of);
    }
    lemma_first_max_first(l, own as nat);
    let t = first_max(l, own as nat) as int;
    assert(((v.word)(w).at)(p, seq![r]) == HloNum::Int(t)) by {
        reveal(finds_first);
    }
    assert(((v.largest)(w).at)(p, seq![r]) == HloNum::Real(l[t])) by {
        reveal(has_largest);
    }
    assert(((v.said)(w).at)(p, seq![r]) == HloNum::Real(l[t])) by {
        reveal(typed_as);
        reveal(same_numbers);
        assert(is_known((v.largest)(w).ty.element, ((v.largest)(w).at)(p, seq![r])));
    }
    assert((v.said)(w).ty.shape == seq![rows]) by {
        reveal(typed_as);
    }
    lemma_word_in_row(v.word, size, w, (p, r), t);
}

// ---------------------------------------------------------------- The token
/// A row of logits in f32 is the row.
proof fn lemma_wide_row(wide: HloMeaning, x: HloMeaning, of: Ty, w: RunStart, c: int, r: int)
    requires
        w.exact,
        x(w).ty == of && of.shape.len() == 2 && float_format(of.element),
        wide(w).ty == (Ty { element: Element::F32, shape: of.shape }),
        same_numbers(wide, x),
        is_row(x(w), c, r),
    ensures
        is_row(wide(w), c, r),
        row_of(wide(w), c, r) == row_of(x(w), c, r),
{
    reveal(is_row);
    reveal(row_of);
    reveal(same_numbers);
    assert forall|e: int| 0 <= e < of.shape[1] implies #[trigger] cell(wide(w), c, r, e)
        == HloNum::Real(real_of(cell(x(w), c, r, e))) by {
        assert(is_known(of.element, cell(x(w), c, r, e)));
    }
    assert(row_of(wide(w), c, r) =~= row_of(x(w), c, r));
}

/// **Whole rows**: `made` are the logits in f32, the first word of the largest and the mark.
pub(crate) proof fn lemma_token_of_rows(
    out: HloMeaning,
    x: HloMeaning,
    made: (HloMeaning, HloMeaning, HloMeaning),
    of: Ty,
    vocab: u64,
    at: int,
)
    requires
        of.shape == seq![of.shape[0], vocab] && float_format(of.element),
        1 <= vocab <= i32::MAX,
        typed_as(x, of) && typed_as(made.0, Ty { element: Element::F32, shape: of.shape }),
        same_numbers(made.0, x),
        finds_first(made.1, made.0) && tells_none(made.2, made.0),
        out == given_lines(made.1, made.2, at, of.shape[0], vocab),
    ensures
        first_of_rows(out, x, of.shape[0], vocab),
{
    let rows = of.shape[0];
    reveal(first_of_rows);
    assert forall|w: RunStart, c: int, r: int|
        w.exact && 0 <= r < rows && is_row(x(w), c, r) implies #[trigger] cell(out(w), c, r, 0)
        == HloNum::Int(first_max(row_of(x(w), c, r), vocab as nat) as int) by {
        assert(x(w).ty == of && made.0(w).ty == (Ty { element: Element::F32, shape: of.shape }))
            by {
            reveal(typed_as);
        }
        lemma_wide_row(made.0, x, of, w, c, r);
        let l = row_of(x(w), c, r);
        assert(l.len() == vocab) by {
            reveal(row_of);
        }
        lemma_first_max_first(l, vocab as nat);
        reveal(finds_first);
        reveal(tells_none);
        let t = first_max(l, vocab as nat) as int;
        lemma_given_lines(made.1, made.2, at, (rows, vocab), w, (c, r), t);
    }
}

/// **A part a chip**: `made` are the logits in f32 and what each chip found.
pub(crate) proof fn lemma_token_of_parts(
    out: HloMeaning,
    x: HloMeaning,
    made: (HloMeaning, ChipFinds),
    of: Ty,
    size: (u64, u64, u64),
    at: int,
)
    requires
        of.shape == seq![size.1, size.2] && float_format(of.element),
        0 < size.0 && 0 < size.2 && size.0 * size.2 <= i32::MAX,
        typed_as(x, of) && typed_as(made.0, Ty { element: Element::F32, shape: of.shape }),
        same_numbers(made.0, x),
        finds(made.1, made.0, of.element, size.1),
        out == given_lines(
            lowest_word(made.1, of.element, size),
            some_broken(made.1.broken, size.1, size.0),
            at,
            size.1,
            (size.0 * size.2) as u64,
        ),
    ensures
        first_of_parts(out, x, size),
{
    let ((parts, rows, own), e) = (size, of.element);
    let vocab = (parts * own) as u64;
    let (word, some) = (lowest_word(made.1, e, size), some_broken(made.1.broken, rows, parts));
    reveal(first_of_parts);
    assert forall|w: RunStart, c: int, r: int|
        w.exact && w.chips == parts && 0 <= c < parts && 0 <= r < rows && parts_known(
            x,
            w,
            r,
        ) implies #[trigger] cell(out(w), c, r, 0) == HloNum::Int(
        first_max(row_of_parts(x, w, own as int, r), (parts * own) as nat) as int,
    ) by {
        let wide = made.0;
        assert(x(w).ty == of && wide(w).ty == (Ty { element: Element::F32, shape: of.shape })) by {
            reveal(typed_as);
        }
        assert forall|p: int| 0 <= p < parts implies #[trigger] is_row(wide(w), p, r) && row_of(
            wide(w),
            p,
            r,
        ) == row_of(x(w), p, r) by {
            assert(is_row(x(w), p, r)) by {
                reveal(parts_known);
            }
            lemma_wide_row(wide, x, of, w, p, r);
        }
        assert(parts_known(wide, w, r)) by {
            reveal(parts_known);
        }
        let (whole, l) = (row_of_parts(wide, w, own as int, r), row_of_parts(x, w, own as int, r));
        assert forall|k: int| 0 <= k < whole.len() implies #[trigger] whole[k] == l[k] by {
            lemma_index_digits(k as nat, parts as nat, own as nat);
            let p = k / own as int;
            assert(is_row(wide(w), p, r));
            reveal(row_of);
            assert(row_of(wide(w), p, r)[k % own as int] == row_of(x(w), p, r)[k % own as int]);
        }
        assert(whole =~= l);
        lemma_lowest_word(made.1, wide, e, size, w, (c, r));
        lemma_some_broken(made.1, wide, e, (rows, parts), w, (c, r));
        vstd::arithmetic::mul::lemma_mul_ordering(parts as int, own as int);
        coral_op_dense::sample::lemma_first_max_range(l, vocab as nat);
        let t = first_max(l, vocab as nat) as int;
        lemma_given_lines(word, some, at, (rows, vocab), w, (c, r), t);
    }
}

// ---------------------------------------------------------------- The first chip's for all
/// `first_of_rows` on `chips` chips.
#[verifier::opaque]
pub(crate) open spec fn first_of_rows_on(
    out: HloMeaning,
    x: HloMeaning,
    chips: int,
    rows: u64,
    n: u64,
) -> bool {
    forall|w: RunStart, c: int, r: int|
        w.exact && w.chips == chips && 0 <= c < chips && 0 <= r < rows && is_row(x(w), c, r)
            ==> #[trigger] cell(out(w), c, r, 0) == HloNum::Int(
            first_max(row_of(x(w), c, r), n as nat) as int,
        )
}

/// On one chip its own token is what it gives.
pub(crate) proof fn lemma_given_rows(
    out: HloMeaning,
    own: HloMeaning,
    x: HloMeaning,
    rows: u64,
    n: u64,
)
    requires
        first_given(out, own, Element::I64, 1),
        first_of_rows(own, x, rows, n),
        1 <= n <= i32::MAX,
    ensures
        first_of_rows_on(out, x, 1, rows, n),
{
    reveal(first_given);
    reveal(first_of_rows);
    reveal(first_of_rows_on);
    assert forall|w: RunStart, c: int, r: int|
        w.exact && w.chips == 1 && 0 <= c < 1 && 0 <= r < rows && is_row(
            x(w),
            c,
            r,
        ) implies #[trigger] cell(out(w), c, r, 0) == HloNum::Int(
        first_max(row_of(x(w), c, r), n as nat) as int,
    ) by {
        coral_op_dense::sample::lemma_first_max_range(row_of(x(w), c, r), n as nat);
        assert(cell(own(w), 0, r, 0) is Int);
    }
}

/// **Every chip finds the same token**, so the first one's is each one's.
pub(crate) proof fn lemma_given_parts_first(
    out: HloMeaning,
    own: HloMeaning,
    x: HloMeaning,
    size: (u64, u64, u64),
)
    requires
        first_given(out, own, Element::I64, size.0 as int),
        first_of_parts(own, x, size),
        0 < size.0 && 1 <= size.0 * size.2 <= i32::MAX,
    ensures
        first_of_parts(out, x, size),
{
    reveal(first_given);
    reveal(first_of_parts);
    assert forall|w: RunStart, c: int, r: int|
        w.exact && w.chips == size.0 && 0 <= c < size.0 && 0 <= r < size.1 && parts_known(
            x,
            w,
            r,
        ) implies #[trigger] cell(out(w), c, r, 0) == HloNum::Int(
        first_max(row_of_parts(x, w, size.2 as int, r), (size.0 * size.2) as nat) as int,
    ) by {
        coral_op_dense::sample::lemma_first_max_range(
            row_of_parts(x, w, size.2 as int, r),
            (size.0 * size.2) as nat,
        );
        assert(cell(own(w), 0, r, 0) is Int);
    }
}

/// On one chip its whole rows are the one part.
pub(crate) proof fn lemma_whole_rows_are_parts(out: HloMeaning, x: HloMeaning, rows: u64, n: u64)
    requires
        first_of_rows_on(out, x, 1, rows, n),
        forall|w: RunStart| (#[trigger] x(w)).ty.shape == seq![rows, n],
    ensures
        first_of_parts(out, x, (1, rows, n)),
{
    reveal(first_of_rows_on);
    reveal(first_of_parts);
    vstd::arithmetic::mul::lemma_mul_basics(n as int);
    assert forall|w: RunStart, c: int, r: int|
        w.exact && w.chips == 1 && 0 <= c < 1 && 0 <= r < rows && parts_known(
            x,
            w,
            r,
        ) implies #[trigger] cell(out(w), c, r, 0) == HloNum::Int(
        first_max(row_of_parts(x, w, n as int, r), (1 * n) as nat) as int,
    ) by {
        assert(is_row(x(w), 0, r)) by {
            reveal(parts_known);
        }
        let (whole, l) = (row_of_parts(x, w, n as int, r), row_of(x(w), 0, r));
        assert forall|e: int| 0 <= e < n implies #[trigger] whole[e] == real_of(
            cell(x(w), 0, r, e),
        ) by {
            vstd::arithmetic::div_mod::lemma_small_mod(e as nat, n as nat);
            vstd::arithmetic::div_mod::lemma_basic_div(e, n as int);
        }
        assert(whole =~= l) by {
            reveal(row_of);
        }
    }
}

} // verus!
