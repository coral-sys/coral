//! The terms of a same-step read where the store has given old pages back: a sum of the served
//! forms with `released_pages[s]` in it, `k` times, alone, last or in front (`same_step_kv_read`,
//! `values_in_window`). Where every page stays the word is not there and the sums are the plain
//! ones.
#[cfg(verus_keep_ghost)]
use crate::entry_page::*;
#[cfg(verus_keep_ghost)]
use crate::kv_terms::*;
#[cfg(verus_keep_ghost)]
use crate::step_terms::*;
#[cfg(verus_keep_ghost)]
use crate::same_step_kv_read::*;
#[cfg(verus_keep_ghost)]
use crate::same_step_kv_read_proof::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// `l + k * released_pages[pt[row]]`.
pub(crate) proof fn lemma_released_pages_term(
    at: (Mem, Args, Point),
    kv: SameStepKvReadSpec,
    l: Linear,
    k: int,
    row: nat,
)
    requires
        row < at.2.len(),
    ensures
        eval_affine(at.0, at.1, at.2, affine_sum(l, left_words(kv.released_page_counts, k, row)))
            == match (
            eval_linear(at.1, at.2, l),
            released_pages_value(at.0, at.1, kv, at.2[row as int]),
        ) {
            (Some(a), Some(y)) => Some(a + k * y),
            _ => None::<int>,
        },
{
    let ws = left_words(kv.released_page_counts, k, row);
    lemma_aff_w0(at.0, at.1, at.2, l);
    lemma_left_words(at.0, at.1, at.2, affine_sum(l, seq![]), kv.released_page_counts, k, row);
    assert(Seq::<(int, Word)>::empty() + ws =~= ws);
}

/// `l + k1 * w1 + k2 * w2 + k * released_pages[pt[row]]`, the words `ws`.
pub(crate) proof fn lemma_released_pages_last(
    at: (Mem, Args, Point),
    kv: SameStepKvReadSpec,
    l: Linear,
    ks: (int, int, int),
    ws: (Word, Word),
    row: nat,
)
    requires
        row < at.2.len(),
    ensures
        eval_affine(
            at.0,
            at.1,
            at.2,
            affine_sum(
                l,
                seq![(ks.0, ws.0), (ks.1, ws.1)] + left_words(kv.released_page_counts, ks.2, row),
            ),
        ) == match (
            eval_linear(at.1, at.2, l),
            word_value(at.0, at.1, at.2, ws.0),
            word_value(at.0, at.1, at.2, ws.1),
            released_pages_value(at.0, at.1, kv, at.2[row as int]),
        ) {
            (Some(a), Some(y1), Some(y2), Some(y)) => Some(a + ks.0 * y1 + ks.1 * y2 + ks.2 * y),
            _ => None::<int>,
        },
{
    lemma_affine_two_words(at, l, ks.0, ks.1, ws);
    lemma_left_words(
        at.0,
        at.1,
        at.2,
        affine_sum(l, seq![(ks.0, ws.0), (ks.1, ws.1)]),
        kv.released_page_counts,
        ks.2,
        row,
    );
}

/// No table counts released pages: the two words stand alone.
proof fn lemma_no_released_pages_in_front(
    at: (Mem, Args, Point),
    kv: SameStepKvReadSpec,
    l: Linear,
    ks: (int, int, int),
    ws: (Word, Word),
    row: nat,
)
    requires
        row < at.2.len(),
        kv.released_page_counts is None,
    ensures
        eval_affine(
            at.0,
            at.1,
            at.2,
            affine_sum(
                l,
                left_words(kv.released_page_counts, ks.2, row) + seq![(ks.0, ws.0), (ks.1, ws.1)],
            ),
        ) == match (
            eval_linear(at.1, at.2, l),
            word_value(at.0, at.1, at.2, ws.0),
            word_value(at.0, at.1, at.2, ws.1),
            released_pages_value(at.0, at.1, kv, at.2[row as int]),
        ) {
            (Some(a), Some(y1), Some(y2), Some(y)) => Some(a + ks.0 * y1 + ks.1 * y2 + ks.2 * y),
            _ => None::<int>,
        },
{
    let (two, front) = (
        seq![(ks.0, ws.0), (ks.1, ws.1)],
        left_words(kv.released_page_counts, ks.2, row),
    );
    assert(front + two =~= two);
    assert(ks.2 * 0 == 0);
    lemma_affine_two_words(at, l, ks.0, ks.1, ws);
}

/// A sum of three products is the same in either order, and there is one exactly where each part
/// is.
proof fn lemma_last_first(
    a: Option<int>,
    ys: (Option<int>, Option<int>, Option<int>),
    ks: (int, int, int),
)
    ensures
        (match (a, ys.2, ys.0, ys.1) {
            (Some(a), Some(y), Some(y1), Some(y2)) => Some(a + ks.2 * y + ks.0 * y1 + ks.1 * y2),
            _ => None::<int>,
        }) == (match (a, ys.0, ys.1, ys.2) {
            (Some(a), Some(y1), Some(y2), Some(y)) => Some(a + ks.0 * y1 + ks.1 * y2 + ks.2 * y),
            _ => None::<int>,
        }),
{
}

/// The words of such a sum, one by one: the count's before the two.
proof fn lemma_counted_words(
    l: Linear,
    f: ReleasedPageCounts,
    ks: (int, int, int),
    ws: (Word, Word),
    row: nat,
)
    ensures
        affine_sum(l, left_words(Some(f), ks.2, row) + seq![(ks.0, ws.0), (ks.1, ws.1)])
            == affine_sum(l, seq![(ks.2, released_count_word(f, row)), (ks.0, ws.0), (ks.1, ws.1)]),
{
    assert(left_words(Some(f), ks.2, row) + seq![(ks.0, ws.0), (ks.1, ws.1)] =~= seq![
        (ks.2, released_count_word(f, row)),
        (ks.0, ws.0),
        (ks.1, ws.1),
    ]);
}

/// The value of the sum of three words, the first of them said last.
proof fn lemma_three_words_first_last(
    at: (Mem, Args, Point),
    l: Linear,
    ks: (int, int, int),
    ws: (Word, Word),
    w: Word,
)
    ensures
        eval_affine(at.0, at.1, at.2, affine_sum(l, seq![(ks.2, w), (ks.0, ws.0), (ks.1, ws.1)]))
            == match (
            eval_linear(at.1, at.2, l),
            word_value(at.0, at.1, at.2, ws.0),
            word_value(at.0, at.1, at.2, ws.1),
            word_value(at.0, at.1, at.2, w),
        ) {
            (Some(a), Some(y1), Some(y2), Some(y)) => Some(a + ks.0 * y1 + ks.1 * y2 + ks.2 * y),
            _ => None::<int>,
        },
{
    lemma_affine_three_words(at, l, ks.2, ks.0, ks.1, (w, ws.0, ws.1));
    let ys = (
        word_value(at.0, at.1, at.2, ws.0),
        word_value(at.0, at.1, at.2, ws.1),
        word_value(at.0, at.1, at.2, w),
    );
    lemma_last_first(eval_linear(at.1, at.2, l), ys, ks);
}

/// A table counts them: its word stands before the two.
proof fn lemma_counted_pages_in_front(
    at: (Mem, Args, Point),
    kv: SameStepKvReadSpec,
    l: Linear,
    ks: (int, int, int),
    ws: (Word, Word),
    row: nat,
)
    requires
        row < at.2.len(),
        kv.released_page_counts is Some,
    ensures
        eval_affine(
            at.0,
            at.1,
            at.2,
            affine_sum(
                l,
                left_words(kv.released_page_counts, ks.2, row) + seq![(ks.0, ws.0), (ks.1, ws.1)],
            ),
        ) == match (
            eval_linear(at.1, at.2, l),
            word_value(at.0, at.1, at.2, ws.0),
            word_value(at.0, at.1, at.2, ws.1),
            released_pages_value(at.0, at.1, kv, at.2[row as int]),
        ) {
            (Some(a), Some(y1), Some(y2), Some(y)) => Some(a + ks.0 * y1 + ks.1 * y2 + ks.2 * y),
            _ => None::<int>,
        },
{
    let f = kv.released_page_counts->0;
    lemma_counted_words(l, f, ks, ws, row);
    lemma_three_words_first_last(at, l, ks, ws, released_count_word(f, row));
    lemma_first_word(at.0, at.1, at.2, f, row);
}

/// `l + k * released_pages[pt[row]] + k1 * w1 + k2 * w2`, the words `ws`: the released pages in
/// front.
pub(crate) proof fn lemma_released_pages_in_front(
    at: (Mem, Args, Point),
    kv: SameStepKvReadSpec,
    l: Linear,
    ks: (int, int, int),
    ws: (Word, Word),
    row: nat,
)
    requires
        row < at.2.len(),
    ensures
        eval_affine(
            at.0,
            at.1,
            at.2,
            affine_sum(
                l,
                left_words(kv.released_page_counts, ks.2, row) + seq![(ks.0, ws.0), (ks.1, ws.1)],
            ),
        ) == match (
            eval_linear(at.1, at.2, l),
            word_value(at.0, at.1, at.2, ws.0),
            word_value(at.0, at.1, at.2, ws.1),
            released_pages_value(at.0, at.1, kv, at.2[row as int]),
        ) {
            (Some(a), Some(y1), Some(y2), Some(y)) => Some(a + ks.0 * y1 + ks.1 * y2 + ks.2 * y),
            _ => None::<int>,
        },
{
    if kv.released_page_counts is None {
        lemma_no_released_pages_in_front(at, kv, l, ks, ws, row);
    } else {
        lemma_counted_pages_in_front(at, kv, l, ks, ws, row);
    }
}

} // verus!
