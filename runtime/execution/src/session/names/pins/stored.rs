//! **The sum that ends a request's positions from before the record**, at one memory: its value,
//! and that of the sum up to a batch token, if the row tables have the batch's words
//! (`lemma_stored_counts`).
#![cfg_attr(not(verus_keep_ghost), allow(unused_imports, dead_code))]
use super::*;
use vstd::prelude::*;

verus! {

/// The two counts over the positions from before the record at item `i` and batched request `q`, if
/// the tables `t` have the batch's words: the steps that the request had, and these with its batch
/// tokens up to the item.
proof fn lemma_stored_terms(
    m: Mem,
    args: Args,
    by: (BatchPages, Batch),
    t: CellTables,
    i: int,
    q: int,
)
    requires
        by.1.wf(),
        cells_match(m, args, by.0, by.1, t),
        0 <= q < by.1.requests@.len(),
    ensures
        ({
            let (old, first) = (by.1.requests@[q].old as int, first_token_index(by.1.den(), q));
            let (pt, f) = (pin_point(i, 0, q), steps_before(t));
            &&& eval_affine(m, args, pt, f) == Some(old) && affine_pinned(f, 1)
            &&& eval_affine(m, args, pt, up_to_token(f)) == Some(old + i - first + 1)
                && affine_pinned(up_to_token(f), 1)
        }),
{
    hide(eval_affine);
    hide(affine_pinned);
    hide(steps_before);
    hide(steps_to_item);
    hide(up_to_token);
    let (bt, r) = (by.1, by.1.requests@[q]);
    let (a, b) = (tokens_before(bt, q), tokens_before(bt, q + 1));
    bt.lemma_start_bounds(q);
    assert(a == first_token_index(bt.den(), q) && b == a + r.count);
    assert(table_word(m, args, t.lens, t.kind, q) == Some(r.old + r.count) && table_word(
        m,
        args,
        t.starts,
        t.kind,
        q + 1,
    ) == Some(b) && table_word(m, args, t.starts, t.kind, q) == Some(a)) by {
        reveal(cells_match);
    }
    lemma_before_term(m, args, t, i, q, (r.old + r.count, b, a));
    lemma_steps_to_item(m, args, by, t, i, q, 1);
    lemma_pinned_terms(t, 1);
    lemma_up_to_item(t);
}

/// `lemma_stored_terms`, for a count from the position on that the word `w` of the batch token
/// says, `y`: both counts have as many fewer.
proof fn lemma_stored_terms_from(
    m: Mem,
    args: Args,
    by: (BatchPages, Batch),
    t: CellTables,
    x: Affine,
    at: (int, int, int),
)
    requires
        by.1.wf(),
        cells_match(m, args, by.0, by.1, t),
        0 <= at.1 < by.1.requests@.len(),
        from_token_word(x) && word_value(m, args, seq![at.0], x.words[0].1) == Some(at.2),
    ensures
        ({
            let (i, q, y) = at;
            let (old, first) = (by.1.requests@[q].old as int, first_token_index(by.1.den(), q));
            let (pt, f) = (pin_point(i, 0, q), steps_before_from(t, x.words[0].1));
            &&& eval_affine(m, args, pt, f) == Some(old - y) && affine_pinned(f, 1)
            &&& eval_affine(m, args, pt, up_to_token(f)) == Some(old + i - first + 1 - y)
                && affine_pinned(up_to_token(f), 1)
        }),
{
    hide(eval_affine);
    hide(affine_pinned);
    let ((i, q, y), w) = (at, x.words[0].1);
    let (old, first) = (by.1.requests@[q].old as int, first_token_index(by.1.den(), q));
    let pt = pin_point(i, 0, q);
    lemma_stored_terms(m, args, by, t, i, q);
    lemma_request_word_pinned(m, args, x, (i, 0, q));
    lemma_up_to_item(t);
    lemma_up_to_item_from(t, w);
    lemma_steps_before_from(m, args, t, w, pt, old, y);
    lemma_steps_from(m, args, t, w, pt, old + i - first + 1, y);
    lemma_pinned_before_from(t, w);
    lemma_pinned_from(t, w);
}

/// The two words of `lemma_stored_counts`.
proof fn lemma_stored_words(
    m: Mem,
    args: Args,
    by: (BatchPages, Batch),
    t: CellTables,
    x: Affine,
    at: (int, int),
)
    requires
        by.1.wf(),
        cells_match(m, args, by.0, by.1, t),
        0 <= at.0 < by.1.requests@.len(),
    ensures
        ({
            let (first, r) = (first_token_index(by.1.den(), at.0), by.1.requests@[at.0]);
            let (pt, ws) = (pin_point(at.1, 0, at.0), stored_form(x, t).words);
            &&& word_value(m, args, pt, ws[0].1) == Some(r.old + r.count)
            &&& word_value(m, args, pt, ws[1].1) == Some(first + r.count)
        }),
{
    hide(word_value);
    let (bt, q) = (by.1, at.0);
    let (first, r) = (first_token_index(bt.den(), q), bt.requests@[q]);
    bt.lemma_start_bounds(q);
    assert(tokens_before(bt, q + 1) == first + r.count);
    assert(table_word(m, args, t.lens, t.kind, q) == Some(r.old + r.count) && table_word(
        m,
        args,
        t.starts,
        t.kind,
        q + 1,
    ) == Some(first + r.count)) by {
        reveal(cells_match);
    }
    lemma_word_at(m, args, t.lens, t.kind, at.1, q, 0);
    lemma_word_at(m, args, t.starts, t.kind, at.1, q, 1);
    assert(steps_before(t).words[0].1 == word_at(t.lens, t.kind, 0) && steps_before(t).words[1].1
        == word_at(t.starts, t.kind, 1));
}

/// The two sums of `lemma_stored_counts`.
proof fn lemma_stored_sums(
    m: Mem,
    args: Args,
    by: (BatchPages, Batch),
    t: CellTables,
    x: Affine,
    at: (int, int),
)
    requires
        by.1.wf(),
        cells_match(m, args, by.0, by.1, t),
        0 <= at.0 < by.1.requests@.len(),
    ensures
        ({
            let (first, r) = (first_token_index(by.1.den(), at.0), by.1.requests@[at.0]);
            let (pt, cut) = (pin_point(at.1, 0, at.0), stored_form(x, t));
            let word = word_value(m, args, seq![at.1], x.words[0].1);
            let y = if from_token_word(x) {
                word->Some_0
            } else {
                0
            };
            (from_token_word(x) ==> word is Some) ==> {
                &&& eval_affine(m, args, pt, cut) == Some(r.old - y)
                &&& eval_affine(m, args, pt, up_to_token(cut)) == Some(r.old + at.1 - first + 1 - y)
                &&& affine_pinned(up_to_token(cut), 1)
            }
        }),
{
    if !from_token_word(x) {
        lemma_stored_terms(m, args, by, t, at.1, at.0);
    } else if let Some(y) = word_value(m, args, seq![at.1], x.words[0].1) {
        lemma_stored_terms_from(m, args, by, t, x, (at.1, at.0, y));
    }
}

/// **What the tables of a port with the positions from before the record say, at batch token `at.1`
/// of batched request `at.0`**, if the tables `t` have the batch's words. The sum `cut` that ends
/// the port's positions is as many steps as the request had before the record, and the one up to
/// the batch token has one more for each batch token of the request up to that one. If the port's
/// name `x` counts from a word of the batch token, both have as many fewer as the word says. The
/// first two words of the sum are the request's length and the end of its batch tokens.
pub proof fn lemma_stored_counts(
    m: Mem,
    args: Args,
    by: (BatchPages, Batch),
    t: CellTables,
    x: Affine,
    at: (int, int),
)
    requires
        by.1.wf(),
        cells_match(m, args, by.0, by.1, t),
        0 <= at.0 < by.1.requests@.len(),
        0 <= at.1 < by.1.requests@[at.0].count,
    ensures
        ({
            let (first, r) = (first_token_index(by.1.den(), at.0), by.1.requests@[at.0]);
            let (pt, cut) = (pin_point(first + at.1, 0, at.0), stored_form(x, t));
            let word = word_value(m, args, seq![first + at.1], x.words[0].1);
            let y = if from_token_word(x) {
                word->Some_0
            } else {
                0
            };
            &&& word_value(m, args, pt, cut.words[0].1) == Some(r.old + r.count)
            &&& word_value(m, args, pt, cut.words[1].1) == Some(first + r.count)
            &&& (from_token_word(x) ==> word is Some) ==> {
                &&& eval_affine(m, args, pt, cut) == Some(r.old - y)
                &&& eval_affine(m, args, pt, up_to_token(cut)) == Some(r.old + at.1 + 1 - y)
                &&& affine_pinned(up_to_token(cut), 1)
            }
        }),
{
    let item = first_token_index(by.1.den(), at.0) + at.1;
    lemma_stored_words(m, args, by, t, x, (at.0, item));
    lemma_stored_sums(m, args, by, t, x, (at.0, item));
}

} // verus!
