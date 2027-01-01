//! **What the session learned stays read** (`lemma_learned_stays`): `learned_was_read` goes on
//! when a record comes home, so that more was read, and when a step is linked, so that the graph of
//! steps grows. Learning a token shows it anew (`lemma_learned_more`).
//!
//! It rests on two facts of the caller. No value is read twice (`emitted_once`): the claim names a
//! word by the last read of its value, so a second read could change it. And there is one feed at
//! most: with several, the claim takes the last one that was read, so a new read over a later feed
//! would change the word of a step that learned over an earlier one.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use super::tokens_read::learned_was_read;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{requests::line, Lineage};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{Emission, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::emitted_once;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecEnv;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::TensorDataV;
#[cfg(verus_keep_ghost)]
use coral_spec::serving::seen::{fed_by, read_over, word_out, word_read, TokenSources};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::read_back::{
    lemma_over_is_read, lemma_read_is_out, lemma_word_feed, lemma_word_out,
};
use vstd::prelude::*;

verus! {

/// **A word that was read stays that word when more is read**, if no value is read twice.
proof fn lemma_word_stays(rd: Seq<Emission>, rd2: Seq<Emission>, a: TokenSources, id: ValueId)
    requires
        rd.is_prefix_of(rd2) && emitted_once(rd2),
        word_out(rd, a, id) is Some,
    ensures
        word_out(rd2, a, id) == word_out(rd, a, id),
{
    let k = lemma_word_out(rd, a, id);
    assert(rd2[k] == rd[k]) by {
        assert(rd[k] == rd2.subrange(0, rd.len() as int)[k]);
    }
    lemma_read_is_out(rd2, a, id, k);
    let k2 = lemma_word_out(rd2, a, id);
    reveal(emitted_once);
    assert(rd2[k].value == rd2[k2].value);
}

/// **The word that step `x` took in on the device stays the one that was read**, when the graph
/// grows behind it and more is read.
proof fn lemma_step_word_stays(
    r: Run,
    r2: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    rd2: Seq<Emission>,
    x: StepId,
)
    requires
        x.0 < r.step_graph.steps.len(),
        r.step_graph.steps.is_prefix_of(r2.step_graph.steps),
        rd.is_prefix_of(rd2) && emitted_once(rd2),
        a.feeds.len() <= 1,
        word_read(r, a, rd, x) is Some,
    ensures
        word_read(r2, a, rd2, x) == word_read(r, a, rd, x),
{
    let i = lemma_word_feed(r, a, rd, x);
    let n = r.step_graph.steps.len() as int;
    assert(r2.step_graph.steps[x.0 as int] == r.step_graph.steps[x.0 as int]) by {
        assert(r.step_graph.steps[x.0 as int] == r2.step_graph.steps.subrange(0, n)[x.0 as int]);
    }
    let id = fed_by(r.step_graph, a, x, i)->0;
    assert(fed_by(r2.step_graph, a, x, i) == Some(id));
    lemma_word_stays(rd, rd2, a, id);
    assert(read_over(r2, a, rd2, x, i));
    lemma_over_is_read(r2, a, rd2, x, i);
    let j = lemma_word_feed(r2, a, rd2, x);
    assert(i == 0 && j == 0);
}

/// **What the session learned stays read**, when a record comes home and when a step is linked: if
/// it learned nothing in between, and the tokens of the learned steps are the same. `was` and
/// `now`: what the session keeps of its steps, its run, and what was read of it, before and after.
pub proof fn lemma_learned_stays(
    was: (Lineage, Run, Seq<Emission>),
    now: (Lineage, Run, Seq<Emission>),
    a: TokenSources,
    cx: CodecEnv,
)
    requires
        learned_was_read(was.0, was.1, a, was.2, cx),
        now.0.learned() == was.0.learned(),
        // The lineage may have linked a step that the run does not have yet: of that one nothing is
        // asked.
        forall|x: StepId| #[trigger]
            was.0.learned().contains(x) && x.0 < now.1.step_graph.steps.len() ==> x.0
                < was.1.step_graph.steps.len() && line(now.0.known_requests().steps, x).token
                == line(was.0.known_requests().steps, x).token,
        was.1.step_graph.steps.is_prefix_of(now.1.step_graph.steps),
        was.2.is_prefix_of(now.2) && emitted_once(now.2),
        a.feeds.len() <= 1,
    ensures
        learned_was_read(now.0, now.1, a, now.2, cx),
{
    let ((s, r, rd), (s2, r2, rd2)) = (was, now);
    reveal(learned_was_read);
    assert forall|x: StepId|
        x.0 < r2.step_graph.steps.len() && #[trigger] s2.learned().contains(x) implies word_read(
        r2,
        a,
        rd2,
        x,
    ) is Some && (line(s2.known_requests().steps, x).token matches Some(t) && t.meaning(cx)
        == word_read(r2, a, rd2, x)) by {
        assert(s.learned().contains(x));
        lemma_step_word_stays(r, r2, a, rd, rd2, x);
    }
}

/// A session that learned nothing yet has nothing to show.
pub proof fn lemma_none_learned(
    s: Lineage,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    cx: CodecEnv,
)
    requires
        s.learned() == Set::<StepId>::empty(),
    ensures
        learned_was_read(s, r, a, rd, cx),
{
    reveal(learned_was_read);
}

/// **Learning one more token**: `read` is a step and a token. The step's output was read and is the
/// word that the token means. Each step that took it in on the device learns that token, and every
/// other learned step is as it was.
pub proof fn lemma_learned_more(
    s: Lineage,
    s2: Lineage,
    r: Run,
    a: TokenSources,
    rd: Seq<Emission>,
    cx: CodecEnv,
    read: (StepId, TensorDataV),
)
    requires
        learned_was_read(s, r, a, rd, cx),
        a.feeds.len() == 1,
        word_out(rd, a, ValueId { step: read.0, node: a.feeds[0].output }) is Some
            && read.1.meaning(cx) == word_out(
            rd,
            a,
            ValueId { step: read.0, node: a.feeds[0].output },
        ),
        forall|x: StepId|
            x.0 < r.step_graph.steps.len() && #[trigger] s2.learned().contains(x) ==> if parent(
                r.step_graph,
                x,
                a.feeds[0].edge,
            ) == Some(read.0) {
                line(s2.known_requests().steps, x).token == Some(read.1)
            } else {
                s.learned().contains(x) && line(s2.known_requests().steps, x).token == line(
                    s.known_requests().steps,
                    x,
                ).token
            },
    ensures
        learned_was_read(s2, r, a, rd, cx),
{
    let (p, v) = read;
    reveal(learned_was_read);
    assert forall|x: StepId|
        x.0 < r.step_graph.steps.len() && #[trigger] s2.learned().contains(x) implies word_read(
        r,
        a,
        rd,
        x,
    ) is Some && (line(s2.known_requests().steps, x).token matches Some(t) && t.meaning(cx)
        == word_read(r, a, rd, x)) by {
        if parent(r.step_graph, x, a.feeds[0].edge) == Some(p) {
            assert(read_over(r, a, rd, x, 0));
            lemma_over_is_read(r, a, rd, x, 0);
            let i = lemma_word_feed(r, a, rd, x);
            assert(i == 0);
        } else {
            assert(s.learned().contains(x));
        }
    }
}

} // verus!
