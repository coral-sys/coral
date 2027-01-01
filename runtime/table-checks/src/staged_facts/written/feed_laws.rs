//! **The laws of the feed table** ([`feed_laws`], [`feed_laws_if`]): `has` is 0 or 1 for every
//! batch token that the plan has room for, `src` is not below 0, and where `has` is 1, `src` is one
//! of the outputs that the GPU keeps.
use super::super::record_params::ParamNames;
use super::super::record_writer::FeedWritePlan;
#[cfg(verus_keep_ghost)]
use super::super::record_feed::{feed_say, feed_token_is, feed_words_are, feeding_step_of, FeedColumn};
#[cfg(verus_keep_ghost)]
use coral_plan_input_tables::column::{column_at, lemma_words_of, word_of};
use super::guarded::GuardedLaw;
use super::laws::IndexedLaw;
#[cfg(verus_keep_ghost)]
use super::{
    guarded::guarded_holds,
    feed::feed_words,
    laws::{law_holds, place_word, sum_value},
    word_laws::{keeps, lemma_each, lemma_word_law, lemma_under, word_keeps, word_keeps_if},
};
use super::word_laws::{all_of_class, below, each, least, line_of, most, guarded_word_law, WordBound};
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// What verified startup knows of a plan's feed table.
#[derive(Clone, Copy)]
pub struct FeedPlan {
    /// Where it goes.
    pub w: FeedWritePlan,
    /// Which parameter is which count.
    pub names: ParamNames,
    /// How many parameters the plan has.
    pub params: usize,
    /// The most outputs that the GPU keeps for the next record.
    pub kept: u32,
}

/// **What a record wrote into the table**, for the steps `prev` whose outputs the GPU has. They are
/// at most as many as it can keep, and the plan's parameter counts them.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn feed_known(
    k: FeedPlan,
    b: Seq<u8>,
    params: Seq<i64>,
    ups: Seq<Option<usize>>,
    prev: Seq<usize>,
) -> bool {
    &&& feed_say(feed_words(b, k.w), ups, prev) && params.len() == k.params && prev.len() <= k.kept
    &&& k.names.prev < params.len() ==> params[k.names.prev as int] == prev.len()
}

/// `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn feed_law(k: FeedPlan, l: IndexedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, ups: Seq<Option<usize>>, prev: Seq<usize>| #[trigger]
        feed_known(k, b, params, ups, prev) ==> law_holds(b, params, l)
}

/// The guarded law `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn feed_law_if(k: FeedPlan, l: GuardedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, ups: Seq<Option<usize>>, prev: Seq<usize>| #[trigger]
        feed_known(k, b, params, ups, prev) ==> guarded_holds(b, params, l)
}

/// `has` of batch token `d`.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills
pub open spec fn feed_has_word(b: Seq<u8>, w: FeedWritePlan, d: int) -> int {
    word_of(b, column_at(w.has_at, WordKindData::I32, w.tokens as int), d)
}

/// `src` of batch token `d`.
// verus-lint: allow(bytes, no-new-open-spec): the block's bytes, which a writer fills
pub open spec fn src_word(b: Seq<u8>, w: FeedWritePlan, d: int) -> int {
    word_of(b, column_at(w.src_at, WordKindData::I32, w.tokens as int), d)
}

/// `has` of batch token `d`, or its `src`.
// verus-lint: allow(bytes, no-new-open-spec): a choice between the two, the term that `plain_law` is matched on
pub open spec fn token_word_said(b: Seq<u8>, w: FeedWritePlan, has: bool, d: int) -> int {
    if has {
        feed_has_word(b, w, d)
    } else {
        src_word(b, w, d)
    }
}

/// The two words of a batch token: 0 and 0, or 1 and the place of one of the kept outputs.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub proof fn lemma_feed_tokens(
    b: Seq<u8>,
    w: FeedWritePlan,
    ups: Seq<Option<usize>>,
    prev: Seq<usize>,
    d: int,
)
    requires
        feed_say(feed_words(b, w), ups, prev),
        0 <= d < w.tokens,
    ensures
        feed_has_word(b, w, d) == if feeding_step_of(ups, d) is Some {
            1int
        } else {
            0
        },
        0 <= src_word(b, w, d) && (feed_has_word(b, w, d) >= 1 ==> src_word(b, w, d) < prev.len()),
{
    let (has, src) = (
        column_at(w.has_at, WordKindData::I32, w.tokens as int),
        column_at(w.src_at, WordKindData::I32, w.tokens as int),
    );
    lemma_words_of(b, has);
    lemma_words_of(b, src);
    reveal(feed_say);
    reveal(feed_words_are);
    let ws = feed_words(b, w);
    assert(feed_token_is(ws.0[d], feeding_step_of(ups, d), prev, FeedColumn::Has));
    assert(feed_token_is(ws.1[d], feeding_step_of(ups, d), prev, FeedColumn::Src));
}

/// A bound that one of the two words keeps for every batch token.
fn plain_law(k: &FeedPlan, s: WordBound, has: bool) -> (l: IndexedLaw)
    requires
        s.sum.d == 0 && s.sum.by is None,
        forall|b: Seq<u8>, params: Seq<i64>, ups: Seq<Option<usize>>, prev: Seq<usize>, d: int|
         #[trigger]
            feed_known(*k, b, params, ups, prev) && 0 <= d < k.w.tokens ==> keeps(
                params,
                s,
                #[trigger] token_word_said(b, k.w, has, d),
            ),
    ensures
        feed_law(*k, l),
{
    let p = each(
        if has {
            k.w.has_at
        } else {
            k.w.src_at
        },
        WordKindData::I32,
        k.w.tokens,
    );
    let l = IndexedLaw { count: all_of_class(k.w.tokens), line: line_of(p, s) };
    proof {
        reveal(feed_law);
        assert forall|b: Seq<u8>, params: Seq<i64>, ups: Seq<Option<usize>>, prev: Seq<usize>|
         #[trigger]
            feed_known(*k, b, params, ups, prev) implies law_holds(b, params, l) by {
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] word_keeps(
                b,
                params,
                (p, s),
                d,
            ) by {
                lemma_each(b, params, p, d);
                assert(keeps(params, s, token_word_said(b, k.w, has, d)));
            }
            lemma_word_law(b, params, l, (p, s));
        }
    }
    l
}

/// The laws of the two words that hold for every batch token, fed or not.
pub fn feed_laws(k: &FeedPlan) -> (r: Vec<IndexedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] feed_law(*k, r@[i]),
{
    let mut laws: Vec<IndexedLaw> = Vec::new();
    let one = most(1);
    proof {
        assert forall|
            b: Seq<u8>,
            params: Seq<i64>,
            ups: Seq<Option<usize>>,
            prev: Seq<usize>,
            has: bool,
            d: int,
        | #[trigger]
            feed_known(*k, b, params, ups, prev) && 0 <= d < k.w.tokens implies 0
            <= #[trigger] token_word_said(b, k.w, has, d) && (has ==> token_word_said(
            b,
            k.w,
            has,
            d,
        ) <= 1) by {
            reveal(feed_known);
            lemma_feed_tokens(b, k.w, ups, prev, d);
        }
    }
    laws.push(plain_law(k, one, true));
    if let Some(low) = least(0) {
        laws.push(plain_law(k, low, true));
        laws.push(plain_law(k, low, false));
    }
    laws
}

/// A bound that `src` keeps where `has` is 1.
fn fed_law(k: &FeedPlan, on: WordBound, s: WordBound) -> (l: GuardedLaw)
    requires
        on.sum.d == 0 && on.sum.by is None && s.sum.d == 0 && (s.sum.by matches Some(p) ==> p.1
            < k.params),
        forall|params: Seq<i64>, x: int| #[trigger] keeps(params, on, x) <==> x >= 1,
        forall|b: Seq<u8>, params: Seq<i64>, ups: Seq<Option<usize>>, prev: Seq<usize>, x: int|
         #[trigger]
            feed_known(*k, b, params, ups, prev) && 0 <= x < prev.len() ==> #[trigger] keeps(
                params,
                s,
                x,
            ),
    ensures
        feed_law_if(*k, l),
{
    let (q, p) = (
        each(k.w.has_at, WordKindData::I32, k.w.tokens),
        each(k.w.src_at, WordKindData::I32, k.w.tokens),
    );
    let tokens = all_of_class(k.w.tokens);
    let l = guarded_word_law(tokens, (q, on), (p, s));
    proof {
        reveal(feed_law_if);
        assert forall|b: Seq<u8>, params: Seq<i64>, ups: Seq<Option<usize>>, prev: Seq<usize>|
         #[trigger]
            feed_known(*k, b, params, ups, prev) implies guarded_holds(b, params, l) by {
            assert(params.len() == k.params && feed_say(feed_words(b, k.w), ups, prev)) by {
                reveal(feed_known);
            }
            assert forall|d: int|
                0 <= d < sum_value(tokens, params, 0) implies #[trigger] word_keeps_if(
                b,
                params,
                (q, on),
                (p, s),
                d,
            ) by {
                lemma_each(b, params, q, d);
                lemma_each(b, params, p, d);
                lemma_feed_tokens(b, k.w, ups, prev, d);
            }
            lemma_under(b, params, l, tokens, (q, on), (p, s));
        }
    }
    l
}

/// **Every law of the batch tokens that the GPU feeds**: `src` is not below 0, below the count of
/// the kept outputs, and below the most that can be kept.
pub fn feed_laws_if(k: &FeedPlan) -> (r: Vec<GuardedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] feed_law_if(*k, r@[i]),
{
    let mut laws: Vec<GuardedLaw> = Vec::new();
    let (Some(on), Some(low)) = (least(1), least(0)) else { return laws };
    let high = most(k.kept as i64 - 1);
    proof {
        assert forall|
            b: Seq<u8>,
            params: Seq<i64>,
            ups: Seq<Option<usize>>,
            prev: Seq<usize>,
            x: int,
        | #[trigger]
            feed_known(*k, b, params, ups, prev) && 0 <= x < prev.len() implies #[trigger] keeps(
            params,
            high,
            x,
        ) by {
            reveal(feed_known);
        }
    }
    laws.push(fed_law(k, on, low));
    laws.push(fed_law(k, on, high));
    if k.names.prev < k.params as u64 {
        let live = below(k.names.prev);
        proof {
            assert forall|
                b: Seq<u8>,
                params: Seq<i64>,
                ups: Seq<Option<usize>>,
                prev: Seq<usize>,
                x: int,
            | #[trigger]
                feed_known(*k, b, params, ups, prev) && 0 <= x
                    < prev.len() implies #[trigger] keeps(params, live, x) by {
                reveal(feed_known);
            }
        }
        laws.push(fed_law(k, on, live));
    }
    laws
}

} // verus!
