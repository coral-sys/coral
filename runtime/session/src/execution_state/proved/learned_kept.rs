//! **What a step learned stays what was read** (`learned_right`), over each call: nothing was
//! learned at the start (`lemma_learned_at_open`), a call that submits nothing leaves the steps and
//! only adds to what was read (`lemma_learned_turn`), and a submission adds steps
//! (`lemma_learned_grown`). A step that learns its token takes it from an output that waits for its
//! client, and the run wrote that output down (`lemma_learned_told`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::{
    quiet::{quiet_beside, same_steps_run},
    submit::run_later,
};
use super::super::steps::run::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::readouts_lines::lemma_run_written_once;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::links::{device_feed_ok, links_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    control::{
        deliver::{candidates::readout_proved, Readout},
        read_tokens::{formed_as_input, lemma_one_meaning, lemma_reads_as, reads_as},
        took_from, StepHandle,
    },
    leaves_given::leaf_ground,
    readouts::emit::outputs_right,
    tokens_read::learned_was_read,
    tokens_stay::{lemma_learned_more, lemma_learned_stays, lemma_none_learned},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{emitted_at, run_extends};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    input_token_at, lemma_step_graph_links, line, schema_links, step_graph_links, Lineage,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::emitted_once;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::{
    seen::{read_of, word_at, word_out, word_read},
    session::every_word,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::read_back::{lemma_read_is_out, lemma_word_feed, lemma_word_out};
use vstd::prelude::*;

verus! {

/// What the invariant says of a run of the state.
proof fn lemma_learned_now<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served)
    requires
        s.holds() && s.is_run(w),
    ensures
        learned_right(s.handle.steps(), w, s.links()),
{
    assert(s.run_holds(w));
    reveal(ExecutionState::run_holds);
}

/// No step learned a token and none was linked: what the invariant said of the run `w` holds.
pub(in crate::execution_state) proof fn lemma_learned_same<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(old: ExecutionState<'a, P, L, R, F, B, K, W>, now: Lineage, w: Served)
    requires
        old.holds() && old.is_run(w),
        now.learned() == old.handle.steps().learned() && now.known_requests().steps
            == old.handle.steps().known_requests().steps && now.schema()
            == old.handle.steps().schema(),
    ensures
        learned_right(now, w, old.links()),
{
    lemma_learned_now(old, w);
    reveal(learned_right);
    reveal(learned_was_read);
}

/// More may have been read since: a run `w2` of the state after a call that submits nothing.
pub(in crate::execution_state) proof fn lemma_learned_turn<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.turned(),
        quiet_beside(t) && same_steps_run(t.w, t.w2),
        t.new.state_holds(),
    ensures
        learned_right(t.new.handle.steps(), t.w2, t.new.links()),
{
    let (s, w, w2, l) = (t.new.handle.steps(), t.w, t.w2, t.old.links());
    let a = word_at(w.d, l, every_word());
    assert(t.new.links() == l && learned_right(s, w, l)) by {
        reveal(quiet_beside);
    }
    reveal(same_steps_run);
    lemma_run_written_once(t.new, w2);
    reveal(learned_right);
    assert(w.r.step_graph.steps.is_prefix_of(w2.r.step_graph.steps));
    lemma_learned_stays((s, w.r, w.r.emitted), (s, w2.r, w2.r.emitted), a, w.sem.codecs);
}

/// What it says of one run `a` of the state, it says of any other.
pub(in crate::execution_state) proof fn lemma_learned_alike<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, a: Served, b: Served)
    requires
        s.state_holds() && s.is_run(b) && alike(a, b),
        learned_right(s.handle.steps(), a, s.links()),
    ensures
        learned_right(s.handle.steps(), b, s.links()),
{
    let (st, here, rd) = (s.handle.steps(), word_at(a.d, s.links(), every_word()), a.r.emitted);
    reveal(alike);
    lemma_run_written_once(s, b);
    reveal(learned_right);
    assert(a.r.step_graph.steps.is_prefix_of(b.r.step_graph.steps) && rd.is_prefix_of(rd));
    lemma_learned_stays((st, a.r, rd), (st, b.r, rd), here, a.sem.codecs);
}

/// Steps may have been linked since, and more may have been read: a run `w2` of the state after a
/// submission.
pub(in crate::execution_state) proof fn lemma_learned_grown<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.turned() && run_later(t.w, t.w2),
        t.new.state_holds() && t.old.fault is None && t.new.links() == t.old.links(),
        ({
            let (a, b) = (t.old.handle.steps(), t.new.handle.steps());
            b.learned() == a.learned() && b.schema() == a.schema()
                && a.known_requests().steps.is_prefix_of(b.known_requests().steps)
        }),
    ensures
        learned_right(t.new.handle.steps(), t.w2, t.new.links()),
{
    let (s, s2, w, w2, l) = (t.old.handle.steps(), t.new.handle.steps(), t.w, t.w2, t.old.links());
    let (a, n) = (word_at(w.d, l, every_word()), s.known_requests().steps.len());
    lemma_all_ran(t.old, w);
    lemma_learned_now(t.old, w);
    lemma_run_written_once(t.new, w2);
    assert forall|x: StepId| #[trigger] s.learned().contains(x) implies x.0 < n && line(
        s2.known_requests().steps,
        x,
    ) == line(s.known_requests().steps, x) by {
        assert(s.known_requests().steps[x.0 as int] == s2.known_requests().steps.subrange(
            0,
            n as int,
        )[x.0 as int]);
    }
    reveal(learned_right);
    assert(w2.d == w.d && w2.sem == w.sem && w.r.step_graph.steps.is_prefix_of(
        w2.r.step_graph.steps,
    ) && w.r.emitted.is_prefix_of(w2.r.emitted)) by {
        reveal(run_later);
        reveal(run_extends);
    }
    lemma_learned_stays((s, w.r, w.r.emitted), (s2, w2.r, w2.r.emitted), a, w.sem.codecs);
}

/// The run of a session that goes on has every step, and so each that learned its token.
proof fn lemma_all_ran<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served)
    requires
        s.holds() && s.is_run(w) && s.fault is None,
    ensures
        w.r.step_graph.steps == s.handle.steps().step_graph().steps,
        s.handle.steps().known_requests().steps.len() == w.r.step_graph.steps.len(),
        forall|x: StepId| #[trigger]
            s.handle.steps().learned().contains(x) ==> x.0 < w.r.step_graph.steps.len(),
{
    assert(s.handle.inv() && s.ran() == s.handle.steps().step_graph().steps.len()) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        reveal(caught_up);
    }
    s.handle.lemma_steps();
    s.handle.steps().lemma_learned_have_lines();
    reveal(ExecutionState::is_run);
    assert(w.r.step_graph.steps =~= s.handle.steps().step_graph().steps);
}

/// A new session's steps learned nothing yet.
pub(in crate::execution_state) proof fn lemma_learned_at_open(s: Lineage, w: Served, l: LinksV)
    requires
        s.learned() == Set::<StepId>::empty(),
    ensures
        learned_right(s, w, l),
{
    reveal(learned_right);
    lemma_none_learned(s, w.r, word_at(w.d, l, every_word()), w.r.emitted, w.sem.codecs);
}

/// The output `x`, which waits for its client, is the word that the run emitted at the node of the
/// feed for the step that gave it.
proof fn lemma_waits_as_word<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, x: Readout)
    requires
        s.holds() && s.is_run(w),
        s.reads.ready().contains(x),
        s.links().feed is Some,
    ensures
        ({
            let id = ValueId { step: StepId(x.note.step as nat), node: s.links().feed->0.from };
            let word = word_out(w.r.emitted, word_at(w.d, s.links(), every_word()), id);
            word is Some && word == x.out@.meaning(w.sem.codecs)
        }),
{
    let (l, rd) = (s.links(), w.r.emitted);
    let a = word_at(w.d, l, every_word());
    let v = SeenOutputs { served: s.stitched(w), links: l, schema: s.handle.steps().schema() };
    let id = ValueId { step: StepId(x.note.step as nat), node: l.feed->0.from };
    assert(l.feed->0.from == l.output) by {
        assert(leaf_ground(s.path.startup().served().d(), l)) by {
            reveal(ExecutionState::state_holds);
        }
        reveal(leaf_ground);
        reveal(links_ok);
        reveal(device_feed_ok);
    }
    assert(readout_proved(v, x)) by {
        assert(s.run_holds(w));
        reveal(ExecutionState::run_holds);
        reveal(outputs_right);
        let i = choose|i: int| 0 <= i < s.reads.ready().len() && s.reads.ready()[i] == x;
        assert(readout_proved(v, s.reads.ready()[i]));
    }
    assert(emitted_at(w.sem, v.served.r, x.invocation.0 as nat, id.step, l.output, x.out@)) by {
        reveal(readout_proved);
    }
    reveal(emitted_at);
    assert(v.served.r.emitted == rd);
    let i = choose|i: int|
        0 <= i < rd.len() && (#[trigger] rd[i]).value == id && x.out@.meaning(w.sem.codecs) == Some(
            rd[i].out,
        );
    assert(read_of(rd, a, id, i));
    lemma_read_is_out(rd, a, id, i);
    let k = lemma_word_out(rd, a, id);
    lemma_run_written_once(s, w);
    reveal(emitted_once);
    assert(rd[k].value == rd[i].value);
}

/// **A step that was told before of the output `x` was told the same**: its line holds `token_id`,
/// which means what `x` means.
pub(in crate::execution_state) proof fn lemma_told_before<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    w: Served,
    x: Readout,
    before: StepHandle,
    token_id: Seq<u8>,
)
    requires
        s.holds() && s.is_run(w) && s.fault is None,
        s.reads.ready().contains(x) && s.links().feed is Some,
        reads_as(
            s.handle.steps().schema(),
            input_token_at(s.handle.steps().schema(), token_id, 0),
            x.out@,
        ),
        s.handle.steps().fact(before) matches Some(f) && f.step == Some(StepId(x.note.step as nat)),
    ensures
        forall|y: StepId|
            #![trigger s.handle.steps().learned().contains(y)]
            s.handle.steps().learned().contains(y) && took_from(s.handle.steps(), y, before)
                ==> line(s.handle.steps().known_requests().steps, y).token == Some(
                input_token_at(s.handle.steps().schema(), token_id, 0),
            ),
{
    let (st, l, cx, rd) = (s.handle.steps(), s.links(), w.sem.codecs, w.r.emitted);
    let (a, v) = (word_at(w.d, l, every_word()), input_token_at(st.schema(), token_id, 0));
    lemma_all_ran(s, w);
    lemma_learned_now(s, w);
    lemma_waits_as_word(s, w, x);
    lemma_feeds_linked(s, w);
    lemma_step_graph_links(l);
    assert forall|y: StepId|
        #![trigger st.learned().contains(y)]
        st.learned().contains(y) && took_from(st, y, before) implies line(
        st.known_requests().steps,
        y,
    ).token == Some(v) by {
        reveal(learned_right);
        reveal(learned_was_read);
        assert(word_read(w.r, a, rd, y) is Some);
        let i = lemma_word_feed(w.r, a, rd, y);
        assert(i == 0);
        let t = line(st.known_requests().steps, y).token->0;
        lemma_reads_as(st.schema(), v, x.out@, cx);
        assert(t.meaning(cx) == v.meaning(cx));
        lemma_one_meaning(st.schema(), t, v, cx);
    }
}

/// The feed edge of the steps is that of the rule's links.
pub(in crate::execution_state) proof fn lemma_feeds_linked<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served)
    requires
        s.holds() && s.is_run(w),
    ensures
        schema_links(s.handle.steps().schema()) == step_graph_links(s.links()),
        s.handle.steps().schema().rule.feed is Some == s.links().feed is Some,
{
    lemma_step_graph_links(s.links());
    reveal(schema_links);
    reveal(ExecutionState::state_holds);
    reveal(engine_right);
}

/// **A step learned the output that it took**: `now` is the lineage in which each step that took
/// its token from `before` and has learned one has learned `token_id`, which means what the output
/// `x` of `before` means; and every other is as it was.
pub(in crate::execution_state) proof fn lemma_learned_told<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    s: ExecutionState<'a, P, L, R, F, B, K, W>,
    now: Lineage,
    w: Served,
    x: Readout,
    before: StepHandle,
    token_id: Seq<u8>,
)
    requires
        s.holds() && s.is_run(w) && s.fault is None,
        s.reads.ready().contains(x) && s.links().feed is Some,
        reads_as(
            s.handle.steps().schema(),
            input_token_at(s.handle.steps().schema(), token_id, 0),
            x.out@,
        ),
        s.handle.steps().fact(before) matches Some(f) && f.step == Some(StepId(x.note.step as nat)),
        now.schema() == s.handle.steps().schema(),
        forall|y: StepId| #[trigger]
            now.learned().contains(y) ==> if took_from(s.handle.steps(), y, before) {
                line(now.known_requests().steps, y).token == Some(
                    input_token_at(s.handle.steps().schema(), token_id, 0),
                )
            } else {
                s.handle.steps().learned().contains(y) && line(now.known_requests().steps, y).token
                    == line(s.handle.steps().known_requests().steps, y).token
            },
    ensures
        learned_right(now, w, s.links()),
{
    let (st, l, p) = (s.handle.steps(), s.links(), StepId(x.note.step as nat));
    let (a, v) = (word_at(w.d, l, every_word()), input_token_at(st.schema(), token_id, 0));
    lemma_all_ran(s, w);
    lemma_learned_now(s, w);
    lemma_waits_as_word(s, w, x);
    lemma_feeds_linked(s, w);
    lemma_step_graph_links(l);
    reveal(learned_right);
    lemma_reads_as(st.schema(), v, x.out@, w.sem.codecs);
    assert forall|y: StepId|
        y.0 < w.r.step_graph.steps.len() && #[trigger] now.learned().contains(y) implies if parent(
        w.r.step_graph,
        y,
        a.feeds[0].edge,
    ) == Some(p) {
        line(now.known_requests().steps, y).token == Some(v)
    } else {
        st.learned().contains(y) && line(now.known_requests().steps, y).token == line(
            st.known_requests().steps,
            y,
        ).token
    } by {
        assert(took_from(st, y, before) == (parent(w.r.step_graph, y, l.feed->0.edge) == Some(p)));
    }
    lemma_learned_more(st, now, w.r, a, w.r.emitted, w.sem.codecs, (p, v));
}

} // verus!
