//! **Which batch tokens take their input on the GPU, by the staged words.** A plan whose rule has a
//! feed edge reads two words for each token: `has`, whether it takes in the output of the step
//! before it, and `src`, the entry of the kept outputs (`last_picks`) that holds that output.
//! `feed_matches` compares every token index of the plan's class with the step graph. The words of
//! a live token say what its step's parent on the feed edge is, and those after the last live token
//! say that nothing is read. So the port has exactly the member that the graph says, under its
//! name, and the kernel reads only entries that the last sampling record wrote. Both words of a
//! token that reads nothing are 0. No port reads `src` there, but since it is 0, every word of the
//! table is fixed and none is left over from an older block. `kept_block::feed` writes the table.
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;
use coral_plan_units::paged_read::TableAt;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Args, Mem};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::page_words::table_word,
    super::record_exits::{lemma_picked_word, picked_index},
    super::record_picks::PicksAt,
    coral_spec::execution::kernel_contract::{member_count, Port},
    coral_spec::execution::memory::{eval_affine, Affine},
};

verus! {

/// The feed table of a plan: i32 words. Its two parts may share a buffer with others or lie in two
/// buffers.
#[derive(Clone, Copy)]
pub struct FeedAt {
    /// `has`, one word for each token index of the class.
    pub has: TableAt,
    /// `src`, one word for each token index of the class.
    pub src: TableAt,
    /// How many batch tokens the class has room for, live or not: as many as the kernel reads.
    pub tokens: u32,
    /// The parameter that counts the kept outputs. The record's arguments set it to the number of
    /// entries that the last record left.
    pub prev: u64,
}

/// What the session says of the tokens that a record takes in on the GPU.
#[derive(Clone, Copy)]
pub struct TokenFeed<'a> {
    /// For each batch token, the step whose output it takes in on the GPU; `None` where the host
    /// gives the token's word.
    pub ups: &'a [Option<usize>],
    /// The steps whose outputs the GPU holds, entry by entry: the live picks of the last record
    /// that wrote the kept outputs.
    pub prev: &'a [usize],
}

/// The two lists of a [`TokenFeed`], for the statements.
pub ghost struct FeedGiven {
    /// The parent of each batch token on the feed edge.
    pub ups: Seq<Option<usize>>,
    /// The step of each entry of the kept outputs.
    pub prev: Seq<usize>,
}

impl TokenFeed<'_> {
    /// The two lists as a `FeedGiven`.
    // verus-lint: allow(no-new-open-spec): the two lists of a record's feed, named
    pub open spec fn given(self) -> FeedGiven {
        FeedGiven { ups: self.ups@, prev: self.prev@ }
    }
}

/// Entry `i` of the kept outputs is step `p`'s.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn entry_of(prev: Seq<usize>, i: int, p: usize) -> bool {
    let own = prev[i] == p;
    own
}

/// The table's words for batch token `t` say what the step graph says of its step: `up` is that
/// step's parent on the feed edge, and entry `i` of the kept outputs belongs to step `prev[i]`.
#[verifier::opaque]
pub open spec fn fed_token_says(
    m: Mem,
    args: Args,
    f: FeedAt,
    up: Option<usize>,
    prev: Seq<usize>,
    t: int,
) -> bool {
    match up {
        None => table_word(m, args, f.has, WordKindData::I32, t) == Some(0int) && table_word(
            m,
            args,
            f.src,
            WordKindData::I32,
            t,
        ) == Some(0int),
        Some(p) => table_word(m, args, f.has, WordKindData::I32, t) == Some(1int) && exists|i: int|
            0 <= i < prev.len() && #[trigger] entry_of(prev, i, p) && table_word(
                m,
                args,
                f.src,
                WordKindData::I32,
                t,
            ) == Some(i),
    }
}

/// The parent of batch token `t` on the feed edge; none after the last live token.
// verus-lint: allow(no-new-open-spec): a lookup that ends where the live rows do
pub open spec fn feeding_step_of(ups: Seq<Option<usize>>, t: int) -> Option<usize> {
    if 0 <= t < ups.len() {
        ups[t]
    } else {
        None
    }
}

/// **The feed table says what the step graph says for every token index of the class**, in memory
/// `m` under `args`.
#[verifier::opaque]
pub open spec fn feed_matches(
    m: Mem,
    args: Args,
    f: FeedAt,
    ups: Seq<Option<usize>>,
    prev: Seq<usize>,
) -> bool {
    let tokens = f.tokens as int;
    &&& ups.len() <= f.tokens
    &&& forall|t: int|
        0 <= t < tokens ==> #[trigger] fed_token_says(m, args, f, feeding_step_of(ups, t), prev, t)
}

/// What the two words for token index `t` may be: `has` is 0 or 1. Where it is 1, `src` is an entry
/// that the last sampling record wrote; where it is 0, `src` is 0.
pub proof fn lemma_feed_tokens(
    m: Mem,
    args: Args,
    f: FeedAt,
    ups: Seq<Option<usize>>,
    prev: Seq<usize>,
    t: int,
)
    requires
        feed_matches(m, args, f, ups, prev),
        0 <= t < f.tokens,
    ensures
        table_word(m, args, f.has, WordKindData::I32, t) == Some(
            if feeding_step_of(ups, t) is Some {
                1int
            } else {
                0
            },
        ),
        feeding_step_of(ups, t) matches Some(p) ==> (table_word(
            m,
            args,
            f.src,
            WordKindData::I32,
            t,
        ) matches Some(i) && 0 <= i < prev.len() && prev[i] == p),
        feeding_step_of(ups, t) is None ==> table_word(m, args, f.src, WordKindData::I32, t)
            == Some(0int),
{
    reveal(feed_matches);
    reveal(fed_token_says);
    assert(fed_token_says(m, args, f, feeding_step_of(ups, t), prev, t));
}

/// The term that reads one i32 word for each token: entry `pt[0]` of table `t`.
// verus-lint: allow(no-new-open-spec): the one form of a feed port's count and entry, compared whole
pub open spec fn token_word_at(t: TableAt) -> Affine {
    picked_index(PicksAt { at: t, kind: WordKindData::I32, entries: 0 })
}

/// The term `token_word_at(t)` at item `i` is word `i` of the table.
pub proof fn lemma_token_word(m: Mem, args: Args, t: TableAt, i: int)
    ensures
        eval_affine(m, args, seq![i], token_word_at(t)) == table_word(
            m,
            args,
            t,
            WordKindData::I32,
            i,
        ),
{
    lemma_picked_word(m, args, PicksAt { at: t, kind: WordKindData::I32, entries: 0 }, i);
}

/// **A feed port has the one member that the step graph says, or none.** Take a port that counts
/// its members by `has` and names them by `src`. At batch token `t` it has a member exactly if the
/// token's step has a parent on the feed edge, and the member's name is an entry that holds this
/// parent's output. The names proof (`feeds_held`) uses it, and adds that key `(-4, i)` names step
/// `prev[i]` and that `ups` is the graph's.
pub proof fn lemma_feed_port(
    m: Mem,
    args: Args,
    f: FeedAt,
    given: FeedGiven,
    port: Port,
    index: Affine,
    t: int,
)
    requires
        feed_matches(m, args, f, given.ups, given.prev),
        port.members == token_word_at(f.has) && port.pin.get() is None,
        index == token_word_at(f.src),
        0 <= t < f.tokens,
    ensures
        member_count(m, args, port, t) == if feeding_step_of(given.ups, t) is Some {
            1int
        } else {
            0
        },
        feeding_step_of(given.ups, t) matches Some(p) ==> (eval_affine(
            m,
            args,
            seq![t],
            index,
        ) matches Some(i) && 0 <= i < given.prev.len() && given.prev[i] == p),
{
    lemma_feed_tokens(m, args, f, given.ups, given.prev, t);
    lemma_token_word(m, args, f.has, t);
    lemma_token_word(m, args, f.src, t);
}

/// **The feed table where the kernel reads it**: if the tables `there` have the same words as `f`
/// over the class, they say the same.
pub proof fn lemma_feed_copied(m: Mem, args: Args, f: FeedAt, there: FeedAt, given: FeedGiven)
    requires
        feed_matches(m, args, f, given.ups, given.prev),
        there.tokens == f.tokens,
        forall|t: int|
            0 <= t < f.tokens ==> #[trigger] table_word(m, args, there.has, WordKindData::I32, t)
                == table_word(m, args, f.has, WordKindData::I32, t),
        forall|t: int|
            0 <= t < f.tokens ==> #[trigger] table_word(m, args, there.src, WordKindData::I32, t)
                == table_word(m, args, f.src, WordKindData::I32, t),
    ensures
        feed_matches(m, args, there, given.ups, given.prev),
{
    reveal(feed_matches);
    reveal(fed_token_says);
    assert forall|t: int| 0 <= t < there.tokens implies #[trigger] fed_token_says(
        m,
        args,
        there,
        feeding_step_of(given.ups, t),
        given.prev,
        t,
    ) by {
        assert(fed_token_says(m, args, f, feeding_step_of(given.ups, t), given.prev, t));
    }
}

} // verus!
