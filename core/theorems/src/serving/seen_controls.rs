//! Controls of the run as it is read (`coral_spec::serving::session::seen_read`): **a page whose
//! word nobody has read is no prompt of another client**, and one whose word was read is.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{feed_parent, input_value, takes_input_token, took_input_tokens};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::{fed_by, read_of, word_at, word_read};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::session::{every_word};
#[cfg(verus_keep_ghost)]
use crate::execution::run::read_back::{
    lemma_fed_word, lemma_read_is_out, lemma_seen_parent, lemma_seen_rest, lemma_seen_word,
    lemma_word_feed, lemma_word_out,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::joins::{leaf_filled, one_feed};
use coral_spec::model::graph::{StepId, ValueId};
use coral_spec::model::value::{TensorDataV};
use coral_spec::serving::links::{LinksV};
use coral_spec::serving::request::{Served};
use coral_spec::serving::seen::{TokenSources};
#[cfg(verus_keep_ghost)]
use crate::serving::seen_rule::seen_of;
use vstd::prelude::*;

verus! {

/// Control: **a server that gives a page to another client before its word was read.** Step `c[i]`
/// of the prompt's chain took its word on the GPU from step `p`, and no output of `p` is among
/// those that the run wrote down. The step keeps its edge, so the chain took in no rows that the
/// claim knows. The same is a word that was read behind the last record that counts: `read_run`
/// cuts it off.
proof fn control_unread_page_refused(
    w: Served,
    l: LinksV,
    a: TokenSources,
    c: Seq<StepId>,
    rows: Seq<TensorDataV>,
    i: int,
    p: StepId,
)
    requires
        l.feed is Some && a == word_at(w.d, l, every_word()),
        0 <= i < c.len() && feed_parent(w.r.step_graph, l, c[i]) == Some(p),
        forall|k: int|
            0 <= k < w.r.emitted.len() ==> (#[trigger] w.r.emitted[k]).value != (ValueId {
                step: p,
                node: l.feed->0.from,
            }),
    ensures
        !took_input_tokens(seen_of(w, a).r, l, w.sem.codecs, c, rows),
{
    let (r, rd, s) = (w.r, w.r.emitted, c[i]);
    if word_read(r, a, rd, s) is Some {
        let k = lemma_word_feed(r, a, rd, s);
        assert(k == 0 && fed_by(r.step_graph, a, s, 0) == Some(
            ValueId { step: p, node: l.feed->0.from },
        ));
        let e = lemma_word_out(rd, a, ValueId { step: p, node: l.feed->0.from });
        assert(rd[e].value == ValueId { step: p, node: l.feed->0.from });
    }
    lemma_seen_rest(r, a, rd);
    lemma_seen_parent(r, a, rd, s, l.feed->0.edge);
    assert(feed_parent(seen_of(w, a).r.step_graph, l, s) == Some(p));
    if took_input_tokens(seen_of(w, a).r, l, w.sem.codecs, c, rows) {
        reveal(took_input_tokens);
        assert(takes_input_token(seen_of(w, a).r, l, c[i]));
    }
}

/// Control: **the same page once its word was read.** Output `e` of the run is the word of step
/// `p`, and it is the prompt's row. The run as it was refuses the step; the run as it is read takes
/// it.
proof fn control_read_page_taken(
    w: Served,
    l: LinksV,
    a: TokenSources,
    s: StepId,
    row: TensorDataV,
    p: StepId,
    e: int,
)
    requires
        l.feed is Some && a == word_at(w.d, l, every_word()) && one_feed(w.r.step_graph, a)
            && leaf_filled(w.r, a),
        feed_parent(w.r.step_graph, l, s) == Some(p),
        0 <= e < w.r.emitted.len() && w.r.emitted[e].value == (ValueId {
            step: p,
            node: l.feed->0.from,
        }) && row.meaning(w.sem.codecs) == Some(w.r.emitted[e].out),
        // Two reads of one value gave one word.
        forall|k: int|
            0 <= k < w.r.emitted.len() && (#[trigger] w.r.emitted[k]).value == w.r.emitted[e].value
                ==> w.r.emitted[k].out == w.r.emitted[e].out,
    ensures
        !took_input_tokens(w.r, l, w.sem.codecs, seq![s], seq![row]),
        took_input_tokens(seen_of(w, a).r, l, w.sem.codecs, seq![s], seq![row]),
{
    let (r, rd, v) = (w.r, w.r.emitted, ValueId { step: p, node: l.feed->0.from });
    reveal(took_input_tokens);
    if took_input_tokens(r, l, w.sem.codecs, seq![s], seq![row]) {
        assert(takes_input_token(r, l, seq![s][0]));
    }
    assert(fed_by(r.step_graph, a, s, 0) == Some(v));
    assert(read_of(rd, a, v, e));
    lemma_read_is_out(rd, a, v, e);
    lemma_fed_word(r, a, rd, s, 0);
    let k = lemma_word_out(rd, a, v);
    lemma_seen_word(r, a, rd, s);
    assert(fed_by(seen_of(w, a).r.step_graph, a, s, 0) is None);
    assert(feed_parent(seen_of(w, a).r.step_graph, l, s) is None);
    assert(input_value(l, s) == ValueId { step: s, node: a.leaf });
}

} // verus!
