//! **The feed table**, column by column: for each batch token, whether it takes its input from an
//! earlier output on the GPU, and which of the kept outputs that is. The words after the last token
//! are 0.
#[cfg(verus_keep_ghost)]
use super::super::record_feed::{feed_token_is, feed_words_are, feeding_step_of, FeedGiven};
use super::super::record_feed::{FeedColumn, TokenFeed};
use coral_plan_input_tables::column::{put, Column};
use coral_plan_input_tables::table::clear;
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::{
    column::{lemma_only_next, lemma_only_same, lemma_words_of, only, word_of, words_of},
    table::empty_from,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// The output that batch token `t` takes in, if any, is one of the kept ones.
// verus-lint: allow(no-new-open-spec): the term that `feed_room` is matched on
pub open spec fn fed_output_is_kept(x: FeedGiven, t: int) -> bool {
    x.ups[t] matches Some(p) ==> x.prev.contains(p)
}

/// The feed says something of each of the record's `steps` tokens, each output that a token takes
/// in is kept, and `n` words hold them all.
#[verifier::opaque]
pub open spec fn feed_room(f: Option<FeedGiven>, steps: int, n: int) -> bool {
    f matches Some(x) && x.ups.len() == steps <= n && x.prev.len() <= i32::MAX && forall|t: int|
        0 <= t < x.ups.len() ==> #[trigger] fed_output_is_kept(x, t)
}

/// The first entry of `prev` that belongs to step `p`.
fn entry_with(prev: &[usize], p: usize) -> (r: Option<usize>)
    ensures
        r matches Some(i) ==> i < prev@.len() && prev@[i as int] == p,
        r is None ==> !prev@.contains(p),
{
    let mut i: usize = 0;
    while i < prev.len()
        invariant
            i <= prev@.len() && forall|k: int| 0 <= k < i ==> #[trigger] prev@[k] != p,
        decreases prev@.len() - i,
    {
        if prev[i] == p {
            return Some(i);
        }
        i += 1;
    }
    None
}

/// Whether a table of `n` words has room for the feed `f` of a record of `steps` tokens.
pub(super) fn feed_has_room(f: &Option<TokenFeed<'_>>, steps: usize, n: usize) -> (r: bool)
    ensures
        r ==> f is Some && feed_room(Some(f->0.given()), steps as int, n as int),
{
    let Some(x) = f else { return false };
    if x.ups.len() != steps || steps > n || x.prev.len() > i32::MAX as usize {
        return false;
    }
    let mut t: usize = 0;
    while t < x.ups.len()
        invariant
            t <= x.ups@.len() && forall|k: int|
                0 <= k < t ==> #[trigger] fed_output_is_kept(x.given(), k),
        decreases x.ups@.len() - t,
    {
        if let Some(p) = x.ups[t] {
            match entry_with(x.prev, p) {
                Some(i) => {
                    assert(x.prev@[i as int] == p);
                },
                None => return false,
            }
        }
        t += 1;
    }
    proof {
        reveal(feed_room);
    }
    true
}

/// **One of the two words of each batch token.** The last record had `was` tokens.
pub(super) fn write_feed(b: &mut [u8], c: &Column, x: &TokenFeed<'_>, w: FeedColumn, was: usize)
    requires
        c.wf(old(b)@.len() as int) && was <= c.n && c.kind == WordKindData::I32 && feed_room(
            Some(x.given()),
            x.ups@.len() as int,
            c.n as int,
        ),
        empty_from(old(b)@, *c, was as int, 0),
    ensures
        feed_words_are(words_of(final(b)@, *c), x.ups@, x.prev@, w),
        only(old(b)@, final(b)@, *c) && final(b)@.len() == old(b)@.len(),
{
    let n = x.ups.len();
    let mut t: usize = 0;
    proof {
        reveal(feed_room);
        lemma_only_same(b@, *c);
    }
    while t < n
        invariant
            n == x.ups@.len() && t <= n <= c.n && c.kind == WordKindData::I32 && x.prev@.len()
                <= i32::MAX,
            c.wf(b@.len() as int) && b@.len() == old(b)@.len() && only(old(b)@, b@, *c),
            forall|k: int| 0 <= k < n ==> #[trigger] fed_output_is_kept(x.given(), k),
            forall|k: int|
                0 <= k < t ==> feed_token_is(#[trigger] word_of(b@, *c, k), x.ups@[k], x.prev@, w),
            forall|k: int|
                t <= k < c.n ==> #[trigger] word_of(b@, *c, k) == word_of(old(b)@, *c, k),
        decreases n - t,
    {
        let ghost mid = b@;
        assert(fed_output_is_kept(x.given(), t as int));
        let v: i64 = match (x.ups[t], w) {
            (None, _) => 0,
            (Some(_), FeedColumn::Has) => 1,
            (Some(p), FeedColumn::Src) => match entry_with(x.prev, p) {
                Some(i) => i as i64,
                None => 0,
            },
        };
        put(b, c, t, v);
        proof {
            lemma_only_next(old(b)@, mid, b@, *c);
            assert forall|k: int| 0 <= k < t + 1 implies feed_token_is(
                #[trigger] word_of(b@, *c, k),
                x.ups@[k],
                x.prev@,
                w,
            ) by {
                if k < t {
                    assert(word_of(b@, *c, k) == word_of(mid, *c, k));
                }
            }
        }
        t += 1;
    }
    let ghost mid = b@;
    let end = if was < n {
        n
    } else {
        was
    };
    assert(empty_from(mid, *c, end as int, 0)) by {
        reveal(empty_from);
    }
    clear(b, c, n, end, 0);
    proof {
        lemma_only_next(old(b)@, mid, b@, *c);
        reveal(empty_from);
        reveal(feed_words_are);
        lemma_words_of(b@, *c);
        assert forall|k: int| 0 <= k < c.n implies feed_token_is(
            #[trigger] word_of(b@, *c, k),
            feeding_step_of(x.ups@, k),
            x.prev@,
            w,
        ) by {
            if k < n {
                assert(word_of(b@, *c, k) == word_of(mid, *c, k));
            }
        }
    }
}

} // verus!
