//! **The values of a client input**, one column for each element: a word for each batch token, or
//! for each output where the input goes by the outputs, and 0 after the last.
use super::rows::{RequestInputWords, BatchSource};
#[cfg(verus_keep_ghost)]
use super::super::{
    record_cells::{lemma_next_tokens, tokens_before},
    record_picks::{output_count_before, lemma_emitting},
    written::cells::lemma_starts_rise,
};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
use coral_plan_input_tables::column::{fill, Column};
use coral_plan_input_tables::table::{clear, copy, copy_text, rise};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{lemma_only_next, lemma_only_same, only, word_of},
    table::{empty_from, run_put},
    word::{fits, word_at},
};
use vstd::prelude::*;

verus! {

/// The place of the first word of batched request `s`: that of its first output if `picked`,
/// otherwise that of its first new token.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn first_of(batch: Batch, picked: bool, s: int) -> int {
    if picked {
        output_count_before(batch, s)
    } else {
        tokens_before(batch, s)
    }
}

/// The new tokens of batched request `s` that have a word: the first of them, and how many there
/// are.
// verus-lint: allow(no-new-open-spec): a few words that every use unfolds
pub open spec fn steps_of(batch: Batch, picked: bool, s: int) -> (int, int) {
    if picked {
        (batch.requests@[s].emit_first() as int, batch.requests@[s].emit_count() as int)
    } else {
        (0, batch.requests@[s].count as int)
    }
}

/// The words of the batched requests lie one after the other.
pub(super) proof fn lemma_first_next(batch: Batch, picked: bool, s: int, n: int)
    requires
        0 <= s <= n <= batch.requests@.len(),
    ensures
        first_of(batch, picked, 0) == 0 && 0 <= first_of(batch, picked, s) <= first_of(
            batch,
            picked,
            n,
        ),
        s < n ==> first_of(batch, picked, s + 1) == first_of(batch, picked, s) + steps_of(
            batch,
            picked,
            s,
        ).1 <= first_of(batch, picked, n),
{
    if picked {
        lemma_emitting(batch, s, n);
    } else {
        lemma_starts_rise(batch, 0, s);
        lemma_starts_rise(batch, s, n);
        if s < n {
            lemma_next_tokens(batch, s);
            lemma_starts_rise(batch, s + 1, n);
        }
    }
}

/// The column has the words of batched request `s` for element `j` of input `x`; `l` is `(x,
/// picked, j)`.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
#[verifier::opaque]
pub open spec fn request_input_written<R: BatchSource>(
    b: Seq<u8>,
    c: Column,
    batch: &R,
    l: (int, bool, int),
    s: int,
) -> bool {
    let (x, picked, j) = l;
    let (from, n) = steps_of(batch.batch(), picked, s);
    let first = first_of(batch.batch(), picked, s);
    forall|k: int|
        first <= k < first + n ==> #[trigger] word_of(b, c, k) == batch.leaf_at(
            x,
            s,
            from + (k - first),
            j,
        )
}

/// The words of each batched request, and 0 after the last word.
// verus-lint: allow(bytes): the block's bytes, which the writer fills
pub(super) open(super) spec fn leaf_is<R: BatchSource>(
    b: Seq<u8>,
    c: Column,
    batch: &R,
    l: (int, bool, int),
) -> bool {
    let n = batch.batch().requests@.len() as int;
    &&& forall|s: int| 0 <= s < n ==> #[trigger] request_input_written(b, c, batch, l, s)
    &&& empty_from(b, c, first_of(batch.batch(), l.1, n), 0)
}

/// The batched requests before `s` keep their words when only words from the first of `s` on are
/// written.
pub(super) proof fn lemma_leaf_stays<R: BatchSource>(
    old: Seq<u8>,
    new: Seq<u8>,
    c: Column,
    batch: &R,
    l: (int, bool, int),
    s: int,
)
    requires
        0 <= s <= batch.batch().requests@.len(),
        forall|k: int|
            0 <= k < first_of(batch.batch(), l.1, s) ==> #[trigger] word_of(new, c, k) == word_of(
                old,
                c,
                k,
            ),
        forall|r: int| 0 <= r < s ==> #[trigger] request_input_written(old, c, batch, l, r),
    ensures
        forall|r: int| 0 <= r < s ==> #[trigger] request_input_written(new, c, batch, l, r),
{
    assert forall|r: int| 0 <= r < s implies #[trigger] request_input_written(
        new,
        c,
        batch,
        l,
        r,
    ) by {
        assert(request_input_written(old, c, batch, l, r));
        reveal(request_input_written);
        lemma_first_next(batch.batch(), l.1, r, s);
    }
}

/// Writes the numbers of element `j` of `r`, for its `n` tokens, from word `at` on.
fn put_request_input(
    b: &mut [u8],
    c: &Column,
    at: usize,
    r: &RequestInputWords<'_>,
    x: (usize, usize),
    elems: Ghost<int>,
)
    requires
        c.wf(old(b)@.len() as int) && at + x.0 <= c.n && x.1 < elems@ && r.covers(
            x.0 as int,
            elems@,
        ) && r.numbers_fit_kind(c.kind, x.0 as int, elems@),
    ensures
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
        forall|k: int|
            at <= k < at + x.0 ==> #[trigger] word_of(final(b)@, *c, k) == r.at(k - at, x.1 as int),
        forall|k: int|
            0 <= k < c.n && !(at <= k < at + x.0) ==> #[trigger] word_of(final(b)@, *c, k)
                == word_of(old(b)@, *c, k),
{
    proof {
        reveal(RequestInputWords::covers);
    }
    let (n, j) = x;
    proof {
        reveal(run_put);
        reveal(RequestInputWords::numbers_fit_kind);
        lemma_only_same(b@, *c);
        assert(x.0 > 0 ==> fits(c.kind, r.at(0, x.1 as int)) && fits(
            c.kind,
            r.at(x.0 - 1, x.1 as int),
        ));
    }
    if n == 0 {
        return;
    }
    match r {
        RequestInputWords::Words(w) => {
            proof {
                assert forall|i: int| 0 <= i < w@.len() implies fits(
                    c.kind,
                    #[trigger] w@[i] as int,
                ) by {
                    assert(fits(c.kind, r.at(i, j as int)));
                }
            }
            copy(b, c, at, w);
        },
        RequestInputWords::Text(text, k) => {
            proof {
                assert forall|i: int| 0 <= i < n implies fits(
                    c.kind,
                    #[trigger] word_at(text@, i * 4, k.den()),
                ) by {
                    assert(fits(c.kind, r.at(i, j as int)));
                }
            }
            copy_text(b, c, at, text, *k, n);
        },
        // They rise by one, so all fit the column's words if the first and the last do.
        RequestInputWords::Rise(v) => rise(b, c, at, n, *v as i64),
        RequestInputWords::Same(w) => {
            let v = w[j];
            assert(fits(c.kind, r.at(0, j as int)));
            fill(b, c, at, at + n, v as i64);
        },
        RequestInputWords::Value(_, _) => {
            let v = r.number(0, j, Ghost(n as int), elems);
            assert(fits(c.kind, r.at(0, j as int)));
            assert(forall|i: int| 0 <= i < n ==> #[trigger] r.at(i, j as int) == r.at(0, j as int));
            fill(b, c, at, at + n, v);
        },
    }
}

/// **Writes element `l.2` of input `l.0`, for all batched requests.** The last record used `was`
/// words.
pub(super) fn write_leaf<R: BatchSource>(
    b: &mut [u8],
    c: &Column,
    source: &R,
    l: (usize, bool, usize),
    was: usize,
) -> (n: usize)
    requires
        source.wf() && was <= c.n && c.wf(old(b)@.len() as int),
        first_of(source.batch(), l.1, source.batch().requests@.len() as int) <= c.n && l.2
            < source.leaf_elems(l.0 as int),
        forall|s: int|
            0 <= s < source.batch().requests@.len()
                ==> #[trigger] source.batch().requests@[s].outputs_inside(),
        source.has_input(l.0 as int, l.1) && source.leaf_fits(l.0 as int, c.kind),
        empty_from(old(b)@, *c, was as int, 0),
    ensures
        leaf_is(final(b)@, *c, source, (l.0 as int, l.1, l.2 as int)),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
        n == first_of(source.batch(), l.1, source.batch().requests@.len() as int),
{
    let n = source.request_count();
    let (x, picked, j) = l;
    let ghost (batch, g) = (source.batch(), (x as int, picked, j as int));
    let mut at: usize = 0;
    let mut s: usize = 0;
    proof {
        lemma_only_same(b@, *c);
        lemma_first_next(batch, picked, 0, n as int);
    }
    while s < n
        invariant
            source.wf() && batch == source.batch() && n == batch.requests@.len() && s <= n && g == (
                x as int,
                picked,
                j as int,
            ),
            at == first_of(batch, picked, s as int) && first_of(batch, picked, n as int) <= c.n && j
                < source.leaf_elems(x as int),
            forall|s: int| 0 <= s < n ==> #[trigger] batch.requests@[s].outputs_inside(),
            source.has_input(x as int, picked) && source.leaf_fits(x as int, c.kind),
            c.wf(b@.len() as int) && b@.len() == old(b)@.len() && only(old(b)@, b@, *c),
            forall|r: int| 0 <= r < s ==> #[trigger] request_input_written(b@, *c, source, g, r),
            forall|k: int|
                at <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - s,
    {
        let ghost mid = b@;
        let many = if picked {
            source.outputs(s).1
        } else {
            source.steps(s).1
        };
        proof {
            lemma_first_next(batch, picked, s as int, n as int);
            assert(batch.requests@[s as int].outputs_inside());
        }
        let r = source.input_words(x, picked, s, at);
        put_request_input(b, c, at, &r, (many, j), Ghost(source.leaf_elems(x as int)));
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
            lemma_leaf_stays(mid, b@, *c, source, g, s as int);
            assert(request_input_written(b@, *c, source, g, s as int)) by {
                reveal(request_input_written);
            }
        }
        at += many;
        s += 1;
    }
    let ghost mid = b@;
    let end = if was < at {
        at
    } else {
        was
    };
    proof {
        assert(empty_from(mid, *c, end as int, 0)) by {
            reveal(empty_from);
        }
    }
    clear(b, c, at, end, 0);
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        lemma_leaf_stays(mid, b@, *c, source, g, n as int);
    }
    at
}

} // verus!
