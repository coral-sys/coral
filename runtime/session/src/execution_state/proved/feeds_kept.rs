//! **The feed table of every record that has one stays the right one**
//! (`clauses::feed_tables_checked`): after a call that submits nothing, and after a submission,
//! which adds one token record. A later link gives no old step another parent, and a later record
//! changes nothing of what the GPU held before an older one.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::quiet::*;
use super::super::steps::run::SessionTransition;
use super::super::steps::submit::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::stitched::lemma_stitched_turns;
#[cfg(verus_keep_ghost)]
use super::written::{
    goes_on, lemma_before_sent, lemma_kept_goes_on, lemma_kinds_sent, lemma_made_goes_on,
    lemma_quiet_goes_on, lemma_sent_goes_on,
};
#[cfg(verus_keep_ghost)]
use super::written_tokens::{lemma_checked_as_kind, lemma_token_made};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::edges::session_edges;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::feeds::{
    fed_as_linked, fed_by, lemma_batch_tokens_match_later_step_graph, none_fed, table_linked,
    up_step,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_path;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::outputs_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::step_records::{lemma_step_ran, steps_in_turn};
use coral_runtime_table_checks::staged_facts::record_check::InvocationCheckInputs;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_linked_in_turn, lemma_parent_prefix};
use coral_runtime_session_tables::lineage::StepSchema;
use coral_spec::model::graph::{StepGraph, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::in_invocation;
use vstd::prelude::*;

verus! {

/// The two lists that a feed table was checked against stay the right ones when more steps are
/// linked.
proof fn lemma_linked_goes_on(
    d0: StepGraph,
    d1: StepGraph,
    g: StepSchema,
    steps: Seq<StepId>,
    prev: Seq<StepId>,
    m: InvocationCheckInputs,
)
    requires
        fed_as_linked(d0, g, steps, prev, m),
        d0.steps.is_prefix_of(d1.steps),
        forall|i: int| 0 <= i < steps.len() ==> (#[trigger] steps[i]).0 < d0.steps.len(),
    ensures
        fed_as_linked(d1, g, steps, prev, m),
{
    reveal(fed_as_linked);
    if let Some(f) = m.fed {
        assert forall|i: int| 0 <= i < d0.steps.len() implies d1.steps[i] == d0.steps[i] by {
            assert(d1.steps.subrange(0, d0.steps.len() as int)[i] == d1.steps[i]);
        }
        assert forall|t: int| 0 <= t < steps.len() implies #[trigger] up_step(f.ups, t) == fed_by(
            d1,
            g,
            steps[t],
        ) by {
            assert(up_step(f.ups, t) == fed_by(d0, g, steps[t]));
            if let Some(e) = session_edges(g).feed {
                lemma_parent_prefix(d0, d1, steps[t], e);
            }
        }
    }
}

/// A step that had no parent on the feed edge gets none when more steps are linked.
proof fn lemma_none_fed_goes_on(d0: StepGraph, d1: StepGraph, g: StepSchema, steps: Seq<StepId>)
    requires
        none_fed(d0, g, steps),
        d0.steps.is_prefix_of(d1.steps),
        forall|i: int| 0 <= i < steps.len() ==> (#[trigger] steps[i]).0 < d0.steps.len(),
    ensures
        none_fed(d1, g, steps),
{
    reveal(none_fed);
    assert forall|i: int| 0 <= i < d0.steps.len() implies d1.steps[i] == d0.steps[i] by {
        assert(d1.steps.subrange(0, d0.steps.len() as int)[i] == d1.steps[i]);
    }
    assert forall|t: int| 0 <= t < steps.len() implies fed_by(
        d1,
        g,
        #[trigger] steps[t],
    ) is None by {
        assert(fed_by(d0, g, steps[t]) is None);
        if let Some(e) = session_edges(g).feed {
            lemma_parent_prefix(d0, d1, steps[t], e);
        }
    }
}

/// **An older record's stays right** in a session that goes on. Its steps are linked ones already.
pub(super) proof fn lemma_feed_goes_on<U>(x0: Written<U>, x1: Written<U>, g: StepSchema, k: int)
    requires
        goes_on(x0, x1),
        0 <= k < x0.kinds.len() && x0.lists.0.len() == x0.kinds.len() && x0.lists.2.len()
            == x0.kinds.len(),
        feed_table_checked(x0, g, k),
        forall|i: int|
            0 <= i < x0.lists.2[k].steps.len() ==> (#[trigger] x0.lists.2[k].steps[i]).0
                < x0.step_graph.steps.len(),
    ensures
        feed_table_checked(x1, g, k),
{
    let (m, block) = choose|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
        feed_table_valid_for_block(x0, g, k, m, block);
    lemma_made_goes_on(x0, x1, k, m, block);
    lemma_kept_goes_on(x0, x1, k);
    assert(x1.lists.2[k] == x0.lists.2[k] && x0.step_graph.steps.is_prefix_of(x1.step_graph.steps))
        by {
        reveal(goes_on);
    }
    if m.feed is Some {
        lemma_linked_goes_on(
            x0.step_graph,
            x1.step_graph,
            g,
            x0.lists.2[k].steps,
            x0.kept_at(k),
            m,
        );
    } else {
        lemma_none_fed_goes_on(x0.step_graph, x1.step_graph, g, x0.lists.2[k].steps);
    }
    if g.values@.len() > 0 {
        let steps = x0.lists.2[k].steps;
        assert forall|i: int|
            0 <= i < x0.step_graph.steps.len() implies #[trigger] x1.step_graph.steps[i]
            == x0.step_graph.steps[i] by {
            assert(x1.step_graph.steps.subrange(0, x0.step_graph.steps.len() as int)[i]
                == x1.step_graph.steps[i]);
        }
        lemma_batch_tokens_match_later_step_graph(x0.step_graph, x1.step_graph, g, steps, m);
    }
    assert(feed_table_valid_for_block(x1, g, k, m, block));
}

/// **Each step that a listed record runs is one of the steps that the listed records run
/// together**, so it is linked.
pub(super) proof fn lemma_steps_listed<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(h: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: int)
    requires
        h.holds() && h.is_run(w),
        0 <= k < h.path.view().lists.2.len(),
    ensures
        forall|i: int|
            0 <= i < h.path.view().lists.2[k].steps.len() ==> (
            #[trigger] h.path.view().lists.2[k].steps[i]).0 < h.ran(),
{
    let (p, l) = (h.path.view(), h.path.view().lists.2);
    assert(h.run_holds(w));
    assert(steps_in_turn(w.r) && path_holds(p, w.d, w.r)) by {
        reveal(ExecutionState::run_holds);
        reveal(outputs_right);
        lemma_stitched_turns(w, h.links(), h.later());
    }
    lemma_path(p, w.d, w.r);
    lemma_records_are(l, w.r);
    assert(l.take(l.len() as int) =~= l);
    assert forall|i: int| 0 <= i < l[k].steps.len() implies (#[trigger] l[k].steps[i]).0
        < h.ran() by {
        assert(w.r.invocations[k].steps[i] == l[k].steps[i]);
        assert(in_invocation(w.r, k, l[k].steps[i]));
        lemma_step_ran(w.r, l, l.len() as int, k, l[k].steps[i]);
    }
}

/// **After a call that submits nothing.**
pub(in crate::execution_state) proof fn lemma_quiet_feeds<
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
        t.before(),
        quiet_beside(t),
    ensures
        feed_tables_checked(t.new.written(), t.new.handle.steps().schema()),
{
    let (x0, x1, g) = (t.old.written(), t.new.written(), t.old.handle.steps().schema());
    lemma_quiet_goes_on(t);
    assert(feed_tables_checked(x0, g) && x0.lists.0.len() == x0.kinds.len() && x0.lists.2.len()
        == x0.kinds.len()) by {
        t.old.lemma_feed_tables_checked();
        t.old.lemma_written_right();
        reveal(written_right);
    }
    reveal(feed_tables_checked);
    assert forall|k: int|
        0 <= k < x1.kinds.len() && ((#[trigger] x1.kinds[k]) is Tokens
            || x1.kinds[k] is OneRequest) implies feed_table_checked(x1, g, k) by {
        assert(x0.kinds[k] == x1.kinds[k]);
        assert(feed_table_checked(x0, g, k));
        let (m, block) = choose|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
            feed_table_valid_for_block(x0, g, k, m, block);
        lemma_made_goes_on(x0, x1, k, m, block);
        lemma_kept_goes_on(x0, x1, k);
        assert(feed_table_valid_for_block(x1, g, k, m, block));
    }
}

/// **After a submission**: the token record's feed table comes from `sent_record`, and the older
/// ones stay.
pub(in crate::execution_state) proof fn lemma_submit_feeds<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        feed_tables_checked(t.new.written(), t.new.handle.steps().schema()),
{
    let (x0, x1, g, n, u) = (
        t.old.written(),
        t.new.written(),
        t.old.handle.steps().schema(),
        t.old.kinds@.len() as int,
        s.updates(),
    );
    lemma_before_sent(t, s);
    lemma_sent_goes_on(t, s);
    lemma_kinds_sent(t, s);
    assert(feed_tables_checked(x0, g)) by {
        reveal(ExecutionState::state_holds);
        reveal(written_right);
    }
    assert(t.new.handle.steps() == s.linked.steps() && s.linked.steps().schema() == g) by {
        reveal(sent_links);
        lemma_linked_in_turn(t.old.handle.steps(), s.links, s.linked.steps(), s.tokens);
    }
    reveal(feed_tables_checked);
    assert forall|k: int|
        0 <= k < x1.kinds.len() && ((#[trigger] x1.kinds[k]) is Tokens
            || x1.kinds[k] is OneRequest) implies feed_table_checked(x1, g, k) by {
        if k < n {
            assert(x1.kinds[k] == x0.kinds[k]);
            assert(feed_table_checked(x0, g, k));
            lemma_steps_listed(t.old, t.w, k);
            lemma_feed_goes_on(x0, x1, g, k);
        } else {
            assert(k == n + u && on_list(t, s));
            lemma_token_made(t, s);
            let (m, block) = (s.c.record().made(), s.c.record().block());
            assert(x1.lists.2[k].steps == s.at.steps@.steps) by {
                lemma_checked_as_kind(t, s);
            }
            assert(table_linked(x1.step_graph, g, x1.lists.2[k].steps, x1.kept_at(k), m)) by {
                reveal(sent_record);
            }
            assert(feed_table_valid_for_block(x1, g, k, m, block));
        }
    }
}

} // verus!
