//! **The feed table, right as it is written** (`feed_written`): for every batch token that the plan
//! has room for, live or not, whether the GPU feeds it and which kept output it takes, by the
//! block's bytes. `lemma_feed_written` gives `feed_matches` from it.
#[cfg(verus_keep_ghost)]
use super::super::{
    record_check::{block_in, parts_inside, InboxPart},
    record_feed::{entry_of, feed_matches, fed_token_says, feeding_step_of, FeedAt},
    record_writer::{feed_for, FeedWritePlan},
};
#[cfg(verus_keep_ghost)]
use super::{lemma_placed_word, word_at};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// The two words of batch token `t`: 0 and 0 if the host gives the token or if it is not live; 1
/// and the place of its parent's output among the kept ones if the GPU feeds it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn fed_token_written(
    b: Seq<u8>,
    w: FeedWritePlan,
    up: Option<usize>,
    prev: Seq<usize>,
    t: int,
) -> bool {
    let (has, src) = (
        word_at(b, w.has_at as int, WordKindData::I32, t),
        word_at(b, w.src_at as int, WordKindData::I32, t),
    );
    match up {
        None => has == 0 && src == 0,
        Some(p) => has == 1 && 0 <= src < prev.len() && entry_of(prev, src, p),
    }
}

/// **Every batch token that the plan has room for has its two words.** `ups`: for each live one,
/// the step whose output it takes on the GPU. `prev`: the steps of the kept outputs.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn feed_written(
    b: Seq<u8>,
    w: FeedWritePlan,
    ups: Seq<Option<usize>>,
    prev: Seq<usize>,
) -> bool {
    &&& ups.len() <= w.tokens
    &&& forall|t: int|
        0 <= t < w.tokens ==> #[trigger] fed_token_written(b, w, feeding_step_of(ups, t), prev, t)
}

/// **A block in which the feed table is written has the table**, in every memory that holds it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
pub(in crate::staged_facts) proof fn lemma_feed_written(
    ma: (Mem, Args),
    parts: Seq<InboxPart>,
    b: Seq<u8>,
    w: FeedWritePlan,
    f: FeedAt,
    given: (Seq<Option<usize>>, Seq<usize>),
)
    requires
        block_in(ma.0, ma.1, parts, b) && parts_inside(parts, b.len() as int),
        feed_for(Some(w), Some(f), parts),
        feed_written(b, w, given.0, given.1),
    ensures
        feed_matches(ma.0, ma.1, f, given.0, given.1),
{
    reveal(feed_matches);
    reveal(feed_written);
    let (kind, tokens) = (WordKindData::I32, f.tokens as int);
    assert forall|t: int| 0 <= t < f.tokens as int implies #[trigger] fed_token_says(
        ma.0,
        ma.1,
        f,
        feeding_step_of(given.0, t),
        given.1,
        t,
    ) by {
        assert(fed_token_written(b, w, feeding_step_of(given.0, t), given.1, t));
        reveal(fed_token_written);
        reveal(fed_token_says);
        lemma_placed_word(ma.0, ma.1, parts, b, (f.has, kind, tokens), w.has_at as int, t);
        lemma_placed_word(ma.0, ma.1, parts, b, (f.src, kind, tokens), w.src_at as int, t);
    }
}

} // verus!
