//! **The entries that the rows of a group have taken, by their truths** (`by_truths` in
//! `emit/blocks/codes.rs`): bit `k mod 32` of a row's word `k / 32` is whether it reads entry `k`,
//! and the group reads the pages of its request's list, all of them.
//!
//! - **What is seen** (`lemma_sees_by_truths`): a row that counts sees the places whose bits are
//!   set, and one that does not sees none.
//! - **Those are its entries** (`lemma_sees_taken`), since a row has no bit set from the number of
//!   its closed entries on. So it is a piece whose places are the entries in their order
//!   ([`super::block_in_order`]).
#[cfg(verus_keep_ghost)]
use super::{
    array_places::lemma_place_of, attention::*, block_asks::*, block_groups::*, block_in_order::*,
    block_rounds::*, block_step::*, entries_told::*, last_rows::*, picked::lemma_row_taken,
    rows::*, rows_stand::line_of_i32, truth_words::*,
};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Number, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, num::*, ops::*, HloMeaning, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod,
    mul::{
        lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
    },
    power2::pow2,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is seen
/// The rows of all groups one behind the other: place `b` of group `g` is row `g * rows + b`.
proof fn lemma_rows_flat((groups, rows, wide): (u64, u64, u64), (g, b, p): (int, int, int))
    requires
        0 <= g < groups && 0 <= b < rows && 0 <= p < wide && groups * rows <= u64::MAX,
    ensures
        ({
            let (deep, flat_rows) = (seq![groups, rows, wide], seq![(groups * rows) as u64, wide]);
            &&& 0 <= g * rows + b < groups * rows
            &&& unflat(deep, flat(flat_rows, seq![g * rows + b, p])) == seq![g, b, p]
            &&& unflat(flat_rows, flat(deep, seq![g, b, p])) == seq![g * rows + b, p]
        }),
{
    let (deep, flat_rows) = (seq![groups, rows, wide], seq![(groups * rows) as u64, wide]);
    let (i, j) = (seq![g, b, p], seq![g * rows + b, p]);
    lemma_mul_nonnegative(g, rows as int);
    lemma_mul_inequality(g + 1, groups as int, rows as int);
    lemma_mul_is_distributive_add_other_way(rows as int, g, 1);
    lemma_mul_basics(rows as int);
    assert(inside(deep, i) && inside(flat_rows, j)) by {
        reveal(inside);
    }
    assert(flat(deep, i) == flat(flat_rows, j)) by {
        reveal_with_fuel(flat, 4);
        assert(deep.drop_last() =~= seq![groups, rows] && i.drop_last() =~= seq![g, b]);
        assert(seq![groups, rows].drop_last() =~= seq![groups] && seq![g, b].drop_last() =~= seq![
            g,
        ]);
        assert(seq![groups].drop_last() =~= Seq::<u64>::empty() && seq![g].drop_last() =~= Seq::<
            int,
        >::empty());
        assert(flat_rows.drop_last() =~= seq![(groups * rows) as u64] && j.drop_last() =~= seq![
            g * rows + b,
        ]);
        assert(seq![(groups * rows) as u64].drop_last() =~= Seq::<u64>::empty());
        assert(seq![g * rows + b].drop_last() =~= Seq::<int>::empty());
    }
    lemma_place_of(deep, i);
    lemma_place_of(flat_rows, j);
}

/// The calls of `by_truths` that say who sees what: the words of all rows one behind the other,
/// opened, laid in their groups again, and a 0 for a row that does not count.
pub(crate) open spec fn sees_by(
    (words, counts): (HloMeaning, HloMeaning),
    (groups, rows, pages): (u64, u64, u64),
) -> HloMeaning {
    let (all, entries) = ((groups * rows) as u64, (pages * 32) as u64);
    let to = Ty { element: Element::Bool, shape: seq![groups, rows, entries] };
    let lines = means::reshape(words, Ty { element: Element::U32, shape: seq![all, pages] });
    means::select(
        means::broadcast(seq![0usize, 1usize], counts, to),
        means::reshape(opened_by(lines, all, pages), to),
        means::constant(Number::Int(0), to),
        to,
    )
}

/// A whole number of 32 bits.
pub(crate) open spec fn word_is_there(n: HloNum) -> bool {
    n is Int && 0 <= n->Int_0 < 0x1_0000_0000
}

/// Bit `i` of a whole number.
pub(crate) open spec fn bit_of(x: int, i: int) -> bool {
    x / (pow2(i as nat) as int) % 2 == 1
}

/// **Row `b` of group `g` sees the places whose bits are set**, if it counts, and else none.
#[verifier::opaque]
pub(crate) open spec fn sees_by_truths(
    (words, counts): (HloMeaning, HloMeaning),
    sees: HloMeaning,
    (groups, rows, pages): (u64, u64, u64),
) -> bool {
    forall|w: RunStart, c: int, g: int, b: int, k: int|
        0 <= g < groups && 0 <= b < rows && 0 <= k < pages * 32 ==> {
            let told = #[trigger] at3(sees(w), c, g, b, k);
            &&& told_at(counts(w), c, (g, b)) == truth(false) ==> told == truth(false)
            &&& told_at(counts(w), c, (g, b)) == truth(true) && word_is_there(
                at3(words(w), c, g, b, k / 32),
            ) ==> told == truth(bit_of(at3(words(w), c, g, b, k / 32)->Int_0, k % 32))
        }
}

/// **The calls do so.**
pub(crate) proof fn lemma_sees_by_truths(
    (words, counts): (HloMeaning, HloMeaning),
    (groups, rows, pages): (u64, u64, u64),
)
    requires
        typed_as(words, Ty { element: Element::U32, shape: seq![groups, rows, pages] }),
        groups * rows <= u64::MAX && pages * 32 <= u64::MAX,
    ensures
        sees_by_truths(
            (words, counts),
            sees_by((words, counts), (groups, rows, pages)),
            (groups, rows, pages),
        ),
{
    let (all, entries) = ((groups * rows) as u64, (pages * 32) as u64);
    let to = Ty { element: Element::Bool, shape: seq![groups, rows, entries] };
    let lines = means::reshape(words, Ty { element: Element::U32, shape: seq![all, pages] });
    let on = opened_by(lines, all, pages);
    let (spread, laid) = (
        means::broadcast(seq![0usize, 1usize], counts, to),
        means::reshape(on, to),
    );
    let sees = sees_by((words, counts), (groups, rows, pages));
    assert forall|w: RunStart, c: int, g: int, b: int, k: int|
        0 <= g < groups && 0 <= b < rows && 0 <= k < pages * 32 implies {
        let told = #[trigger] at3(sees(w), c, g, b, k);
        &&& told_at(counts(w), c, (g, b)) == truth(false) ==> told == truth(false)
        &&& told_at(counts(w), c, (g, b)) == truth(true) && word_is_there(
            at3(words(w), c, g, b, k / 32),
        ) ==> told == truth(bit_of(at3(words(w), c, g, b, k / 32)->Int_0, k % 32))
    } by {
        let (i, p, q) = (seq![g, b, k], k / 32, k % 32);
        assert(Seq::new(2, |d: int| i[seq![0usize, 1usize][d] as int]) =~= seq![g, b]);
        assert((spread(w).at)(c, i) == told_at(counts(w), c, (g, b)));
        lemma_rows_flat((groups, rows, entries), (g, b, k));
        lemma_rows_flat((groups, rows, pages), (g, b, p));
        let row = g * rows + b;
        assert(on(w).ty.shape == seq![all, entries]);
        assert((laid(w).at)(c, i) == cell(on(w), c, row, k));
        assert(words(w).ty.shape == seq![groups, rows, pages]) by {
            reveal(typed_as);
        }
        assert(cell(lines(w), c, row, p) == at3(words(w), c, g, b, p));
        lemma_fundamental_div_mod(k, 32);
        lemma_mul_is_commutative(32, p);
        if let HloNum::Int(x) = at3(words(w), c, g, b, p) {
            if 0 <= x < 0x1_0000_0000 {
                lemma_opened(lines, (all, pages), w, (c, row, p, q), x);
            }
        }
        reveal(select);
        reveal(number);
    }
    reveal(sees_by_truths);
}

// ---------------------------------------------------------------- The rows' own entries
/// The words that the groups' rows have: those of the step's rows.
#[verifier::opaque]
pub(crate) open spec fn words_of_rows(
    (taken, of): (HloMeaning, HloMeaning),
    l: RowsLaid,
    (rows, pages): (int, int),
) -> bool {
    forall|w: RunStart, c: int, m: int, b: int, p: int|
        0 <= m < l.groups && 0 <= b < l.many && 0 <= p < pages && (told_at(
            (l.row)(w),
            c,
            (m, b),
        ) matches HloNum::Int(t) && 0 <= t < rows) ==> #[trigger] at3(taken(w), c, m, b, p) == at2(
            of(w),
            c,
            l.row_at((w, c), (m, b)),
            p,
        )
}

/// **A text that takes them has them.**
pub(crate) proof fn lemma_words_of_rows(
    of: HloMeaning,
    l: RowsLaid,
    (rows, groups, many, pages): (u64, u64, u64, u64),
)
    requires
        typed_as(l.row, laid_type(groups, many)),
        typed_as(of, Ty { element: Element::U32, shape: seq![rows, pages] }),
    ensures
        ({
            let to = Ty { element: Element::U32, shape: seq![groups, many, pages] };
            words_of_rows((means::take_rows(of, l.row, to), of), l, (rows as int, pages as int))
        }),
{
    let to = Ty { element: Element::U32, shape: seq![groups, many, pages] };
    let taken = means::take_rows(of, l.row, to);
    reveal(typed_as);
    assert forall|w: RunStart, c: int, m: int, b: int, p: int|
        0 <= m < l.groups && 0 <= b < l.many && 0 <= p < pages && (told_at(
            (l.row)(w),
            c,
            (m, b),
        ) matches HloNum::Int(t) && 0 <= t < rows) implies #[trigger] at3(taken(w), c, m, b, p)
        == at2(of(w), c, l.row_at((w, c), (m, b)), p) by {
        let (t, rest) = (l.row_at((w, c), (m, b)), seq![p]);
        lemma_gathered((of, l.row), to, (w, c), (m, b), rest);
        assert(seq![m, b] + rest =~= seq![m, b, p] && seq![t] + rest =~= seq![t, p]);
    }
    reveal(words_of_rows);
}

/// **The rows of a group see the entries that they have taken, at their own places.**
pub(crate) proof fn lemma_sees_taken(
    (a, l): (BlocksAsked, RowsLaid),
    (words, sees): (HloMeaning, HloMeaning),
    x: Truths,
    (groups, rows, pages): (u64, u64, u64),
    step: int,
)
    requires
        sees_by_truths((words, l.counts), sees, (groups, rows, pages)) && a.taken == Some(x),
        x.many == pages && l.groups == groups && l.many == rows,
        words_of_rows((words, x.words), l, (step, pages as int)),
        forall|w: RunStart, c: int| (#[trigger] (a.near.calls)(w, c)).z.rows == step,
    ensures
        sees_in_order(a, l, (sees, pages * 32)),
{
    let asks = StepAsks::Entries(a);
    assert forall|at: (RunStart, int), live: int, m: int, p: int, r: int, b: int, k: int|
        #![trigger asks.lists_right(at, live), asks.call(at).is_row_of(l.row_at(at, (m, p)), r), at3(sees(at.0), at.1, m, b, k)]
        asks.lists_right(at, live) && of_one_request(l, asks.call(at), at, live) && a.choice_known(
            at,
            r,
        ) && 0 <= m < l.groups && 0 <= p < l.many && l.counts_at(at, (m, p)) && asks.call(
            at,
        ).is_row_of(l.row_at(at, (m, p)), r) && 0 <= b < l.many && 0 <= k < pages * 32 implies at3(
        sees(at.0),
        at.1,
        m,
        b,
        k,
    ) == truth(l.counts_at(at, (m, b)) && sees_entry(a, at, l.row_at(at, (m, b)), k)) by {
        let (w, c) = at;
        assert(is_truth(told_at((l.counts)(w), c, (m, b)))) by {
            reveal(of_one_request);
        }
        reveal(sees_by_truths);
        if l.counts_at(at, (m, b)) {
            let t = l.row_at(at, (m, b));
            lemma_counted_row_is_live((a, l), (at, live), (m, p));
            lemma_counted_row_is_live((a, l), (at, live), (m, b));
            assert(asks.call(at).is_row_of(l.row_at(at, (m, 0)), r));
            assert(asks.call(at).is_row_of(t, r));
            let closed = (a.far)(w, c).has(t);
            assert(x.right(at, t, closed)) by {
                reveal(BlocksAsked::choice_known);
            }
            assert(0 <= k / 32 < pages && 0 <= k % 32 < 32);
            assert(at3(words(w), c, m, b, k / 32) == at2((x.words)(w), c, t, k / 32)) by {
                assert(0 <= t < asks.call(at).z.rows) by {
                    reveal(PagedCall::tables_right);
                    reveal(PagedCall::rows_by_request);
                }
                reveal(words_of_rows);
            }
            reveal(Truths::right);
            let _ = at2((x.words)(w), c, t, k / 32);
            if closed <= k {
                assert(!x.takes(at, t, k));
            }
        }
    }
    reveal(sees_in_order);
}

} // verus!
