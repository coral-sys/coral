//! **A batch token that takes in an output on the GPU reads the right one** (`feeds_right`, one
//! line of what is said of the record): each token record was sent the feed table that its block
//! was checked for (`feed_tables_checked`), so its words are in memory where a unit starts, and
//! they say what the step graph says.
//!
//! - The block is the one that `feed_table_checked` speaks of. It is in memory for the same reason
//!   as the tables of the batch are (`serving_names::lemma_block_here`).
//! - The two lists that it was checked for were made on the session's step graph. The run's graph
//!   is that one up to the last step that ran, and a record names only steps that ran, so its batch
//!   tokens have the same parents in both (`lemma_linked_in_run`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::stitched::lemma_stitched_turns;
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::groups_ground::lemma_groups_ground;
#[cfg(verus_keep_ghost)]
use super::serving_names::{
    lemma_arrive_ground, lemma_block_here, lemma_kind_known, lemma_session_ground, serving_at,
};
#[cfg(verus_keep_ghost)]
use super::records_upload::is_update;
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    feeds::{
        fed_as_linked, fed_by, lemma_feeds_held, lemma_batch_tokens_match_later_step_graph,
        batch_tokens_match_step_graph,
    },
    groups_there::groups_ground,
    in_session::{
        feeds_right, kept_for, kinds_opened_to, lemma_feeds_lines, lemma_kinds_lines,
        lemma_recorded_lines, lemma_recorded_run, named_run, names_recorded,
    },
    items::record_kind,
    kept_there::{lemma_kept_agree, steps_below},
    lemma_named_lines, named_as, runs_none, batched_requests_of_kind,
    step_across::names_over,
    words_there::{block_read, rows_read, SentBlock},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_ok::{opened_ok, plan_ok};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::words::names_words;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::{lemma_path, lemma_state};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::outputs_right;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::step_records::{lemma_name_ran, steps_in_turn};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{batch_steps, frame_names, lemma_token_names};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::params_are;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::{
    block_checked, bufs_judged, carried_outside, leaves_hold, tokens_are_outputs,
    InvocationCheckInputs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::places_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::StepSchema;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::invocation_shape_ok;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{parent, StepGraph, StepId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::ItemKey;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::unfinished_run::lemma_finished_invocations;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::Run;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::invocation_physical;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- 1. The steps of a listed record
/// **Every step of a record's batch tokens is a step of the run**: the record names each by its
/// token index.
proof fn lemma_rows_in_run(r: Run, q: int, bt: Batch, prev: Seq<StepId>)
    requires
        steps_in_turn(r),
        0 <= q < r.invocations.len(),
        names_over(
            r.invocations[q].names,
            SubmittedAs::Tokens(bt),
            batched_requests_of_kind(SubmittedAs::Tokens(bt)).names(StepId(0)),
            prev,
        ),
    ensures
        forall|t: int|
            0 <= t < batch_steps(bt.den(), bt.den().len() as int).len() ==> (#[trigger] batch_steps(
                bt.den(),
                bt.den().len() as int,
            )[t]).0 < r.step_graph.steps.len(),
{
    let (b, kind) = (bt.den(), SubmittedAs::Tokens(bt));
    let steps = batch_steps(b, b.len() as int);
    let names = frame_names(b, StepId(0));
    let sent = r.invocations[q].names;
    assert(batched_requests_of_kind(kind).names(StepId(0)) == names);
    assert forall|t: int| 0 <= t < steps.len() implies (#[trigger] steps[t]).0
        < r.step_graph.steps.len() by {
        let key = ItemKey { group: -2, index: t };
        lemma_token_names(b, StepId(0), t);
        lemma_kept_agree(sent, kind, names, prev, key);
        lemma_name_ran(r, q, key);
    }
}

/// Each step that a listed record runs is one of the linked steps, so each kept output is of such a
/// step (`lemma_kept_ran`). This is for a session that did not stop: a record that failed half way
/// is on the list too, and nothing says that its batch is well formed.
pub(super) proof fn lemma_steps_linked<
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
        s.fault is None,
    ensures
        forall|q: int|
            0 <= q < s.kinds@.len() ==> steps_below(
                #[trigger] s.kinds@[q],
                s.handle.steps().step_graph().steps.len(),
            ),
{
    let (p, h, r) = (s.path.view(), s.session(), w.r);
    assert(s.state_holds() && s.run_holds(w));
    s.lemma_path_state_and_numbers();
    s.lemma_written_right();
    s.lemma_engine_right();
    reveal(ExecutionState::run_holds);
    lemma_path(p, w.d, r);
    lemma_state(p, w.d);
    lemma_records_are(p.lists.2, r);
    assert(s.kinds@.len() == p.lists.2.len() && p.lists.0.len() == p.lists.2.len()) by {
        reveal(written_right);
    }
    assert(p.next == p.lists.2.len()) by {
        reveal(numbers_right);
    }
    assert(steps_in_turn(r)) by {
        reveal(outputs_right);
        lemma_stitched_turns(w, s.links(), s.later());
    }
    assert(r.step_graph.steps.len() <= s.handle.steps().step_graph().steps.len()) by {
        reveal(ExecutionState::is_run);
        reveal(engine_right);
    }
    assert forall|q: int| 0 <= q < s.kinds@.len() implies steps_below(
        #[trigger] s.kinds@[q],
        s.handle.steps().step_graph().steps.len(),
    ) by {
        reveal(steps_below);
        if let SubmittedAs::Tokens(bt) = s.kinds@[q] {
            let k = q as nat;
            assert(names_recorded(h, r, k)) by {
                reveal(names_right);
            }
            lemma_recorded_lines(h, r, k);
            assert(named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q)));
            lemma_named_lines(h.lists.2[q], q, h.kinds[q], kept_for(h, q));
            lemma_rows_in_run(r, q, bt, kept_for(h, q));
        }
    }
}

// ---------------------------------------------------------------- 2. The block that a record's
// feed table is in
/// What the check of a block without a feed table says holds whichever batch tokens it was told
/// read their token on the GPU.
proof fn lemma_unfed(bytes: Seq<u8>, m: InvocationCheckInputs)
    requires
        block_checked(bytes, m) && m.feed is None,
    ensures
        block_checked(bytes, InvocationCheckInputs { fed: None, ..m }),
{
    let u = InvocationCheckInputs { fed: None, ..m };
    reveal(block_checked);
    assert(bufs_judged(u)) by {
        reveal(bufs_judged);
    }
    assert(carried_outside(u)) by {
        reveal(carried_outside);
    }
    assert(u.every_step ==> tokens_are_outputs(u)) by {
        reveal(tokens_are_outputs);
    }
    assert(leaves_hold(bytes, u)) by {
        reveal(leaves_hold);
    }
}

/// The block of record `n` that `feed_table_checked` speaks of, `of`, with what it was checked for,
/// as the names proof reads it. A plan without a feed table was checked for no batch token that is
/// fed on the GPU.
// verus-lint: allow(bytes): the block that the record was sent, compared whole
spec fn feed_block<U>(x: Written<U>, n: int, of: (InvocationCheckInputs, Seq<u8>)) -> SentBlock {
    let (m, block) = of;
    SentBlock {
        table_places: x.opened[x.lists.2[n].plan as int].spec_table_places(),
        block,
        made: if m.feed is Some {
            m
        } else {
            InvocationCheckInputs { fed: None, ..m }
        },
    }
}

/// **The steps of a record have the same parents in the run's step graph as in the session's**,
/// which also has the steps linked since.
proof fn lemma_linked_in_run(
    step_graphs: (StepGraph, StepGraph),
    n: int,
    g: StepSchema,
    steps: Seq<StepId>,
    prev: Seq<StepId>,
    m: InvocationCheckInputs,
)
    requires
        0 <= n <= step_graphs.0.steps.len() && step_graphs.1.steps == step_graphs.0.steps.take(n),
        fed_as_linked(step_graphs.0, g, steps, prev, m),
        forall|t: int| 0 <= t < steps.len() ==> (#[trigger] steps[t]).0 < n,
    ensures
        fed_as_linked(step_graphs.1, g, steps, prev, m),
{
    reveal(fed_as_linked);
    assert forall|t: int| 0 <= t < steps.len() implies fed_by(step_graphs.1, g, #[trigger] steps[t])
        == fed_by(step_graphs.0, g, steps[t]) by {
        assert(step_graphs.1.steps[steps[t].0 as int] == step_graphs.0.steps[steps[t].0 as int]);
    }
}

/// **Token record `n` has the block that `feed_table_checked` speaks of in memory.**
proof fn lemma_feed_block_read<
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
    k: nat,
    ck: Checkpoint<F>,
    n: int,
    bt: Batch,
    of: (InvocationCheckInputs, Seq<u8>),
)
    requires
        serving_at(s, w, k, ck),
        0 < n <= k,
        s.kinds@[n] == SubmittedAs::Tokens(bt),
        feed_table_valid_for_block(s.written(), s.handle.steps().schema(), n, of.0, of.1),
    ensures
        block_read(s.written().raw, w.r, n, feed_block(s.written(), n, of), bt),
{
    let (p, x, r, g) = (s.path.view(), s.written(), w.r, s.handle.steps().schema());
    lemma_session_ground(s, w, k, ck);
    lemma_records_are(p.lists.2, r);
    let (m, block) = of;
    let (b, q) = (feed_block(x, n, of), x.lists.2[n].plan as int);
    assert(x.lists.2[n].plan < x.opened.len()) by {
        reveal(written_right);
        assert(record_written(x, n));
        reveal(record_written);
    }
    // Its plan is one that computes tokens, and not a copy's, which has no words for them.
    assert(p.opened.0.spec_plans()[q].spec_plan_invocation_kind() == record_kind(s.kinds@[n])) by {
        assert(kinds_opened_to(s.session(), k)) by {
            reveal(names_right);
        }
        lemma_kinds_lines(s.session(), k);
        assert(record_kind(s.session().kinds[n])
            == s.session().opened.0.spec_plans()[s.session().lists.2[n].plan as int].spec_plan_invocation_kind());
    }
    assert(places_opened(x.raw, q, b.table_places) && names_words(x.raw, q, b.table_places)) by {
        assert(plan_ok::<B, K>(
            p.opened.0.spec_plans()[q],
            p.opened.1,
            p.host.0,
            p.opened.0.spec_hosts(),
            q,
        )) by {
            reveal(opened_ok);
        }
        reveal(plan_ok);
    }
    lemma_arrive_ground(s, w, k, ck);
    assert(!is_update(p, r, n)) by {
        lemma_kind_known(s, w, k, ck, n);
    }
    lemma_block_here(p, x.raw, r, (k, n), b.table_places, block);
    if m.feed is None {
        lemma_unfed(block, m);
    }
    assert(params_are(m.params, r.invocations[n].args)) by {
        reveal(params_are);
    }
    reveal(rows_read);
    reveal(block_read);
}

/// **The two lists that the block was checked for are the right ones in the run.**
proof fn lemma_feed_block_linked<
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
    k: nat,
    ck: Checkpoint<F>,
    n: int,
    bt: Batch,
    of: (InvocationCheckInputs, Seq<u8>),
)
    requires
        serving_at(s, w, k, ck),
        0 < n <= k,
        s.kinds@[n] == SubmittedAs::Tokens(bt),
        feed_table_valid_for_block(s.written(), s.handle.steps().schema(), n, of.0, of.1),
    ensures
        fed_as_linked(
            w.r.step_graph,
            s.handle.steps().schema(),
            batch_steps(bt.den(), bt.den().len() as int),
            kept_for(s.session(), n),
            feed_block(s.written(), n, of).made,
        ),
        s.handle.steps().schema().values@.len() > 0 ==> batch_tokens_match_step_graph(
            w.r.step_graph,
            s.handle.steps().schema(),
            batch_steps(bt.den(), bt.den().len() as int),
            feed_block(s.written(), n, of).made,
        ),
{
    let (p, h, x, r, g) = (s.path.view(), s.session(), s.written(), w.r, s.handle.steps().schema());
    let (m, _) = of;
    if m.feed is None {
        reveal(fed_as_linked);
    }
    if m.feed is Some || g.values@.len() > 0 {
        lemma_session_ground(s, w, k, ck);
        lemma_records_are(p.lists.2, r);
        lemma_recorded_lines(h, r, k);
        assert(named_as(h.lists.2[n], n, h.kinds[n], kept_for(h, n)));
        lemma_named_lines(h.lists.2[n], n, h.kinds[n], kept_for(h, n));
        assert(s.state_holds() && s.run_holds(w));
        assert(steps_in_turn(r)) by {
            reveal(ExecutionState::run_holds);
            reveal(outputs_right);
            lemma_stitched_turns(w, s.links(), s.later());
        }
        lemma_rows_in_run(r, n, bt, kept_for(h, n));
        assert(s.ran() <= x.step_graph.steps.len()) by {
            s.lemma_engine_right();
            reveal(engine_right);
        }
        assert(r.step_graph.steps == x.step_graph.steps.take(s.ran() as int)) by {
            reveal(ExecutionState::is_run);
        }
        let steps = batch_steps(bt.den(), bt.den().len() as int);
        assert(x.lists.2[n].steps == steps && x.kept_at(n) == kept_for(h, n));
        if m.feed is Some {
            lemma_linked_in_run(
                (x.step_graph, r.step_graph),
                s.ran() as int,
                g,
                steps,
                kept_for(h, n),
                m,
            );
        }
        if g.values@.len() > 0 {
            let made = feed_block(x, n, of).made;
            assert(batch_tokens_match_step_graph(x.step_graph, g, steps, made)) by {
                assert(batch_tokens_match_step_graph(x.step_graph, g, steps, m));
                reveal(batch_tokens_match_step_graph);
            }
            lemma_batch_tokens_match_later_step_graph(x.step_graph, r.step_graph, g, steps, made);
        }
    }
}

/// **Each port that reads a kept output reads the one that the step graph says**, for records 0 to
/// `k`.
pub(super) proof fn lemma_feed_tokens<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>)
    requires
        serving_at(s, w, k, ck),
    ensures
        feeds_right(s.session(), w.d, w.r, k),
{
    let (p, h, x, r, g) = (s.path.view(), s.session(), s.written(), w.r, s.handle.steps().schema());
    let j = named_run(h);
    let given = |n: int|
        choose|o: (InvocationCheckInputs, Seq<u8>)| #[trigger]
            feed_table_valid_for_block(x, g, n, o.0, o.1);
    let sent = |n: int| feed_block(x, n, given(n));
    lemma_session_ground(s, w, k, ck);
    lemma_records_are(p.lists.2, r);
    lemma_recorded_lines(h, r, k);
    lemma_recorded_run(h, r, k);
    assert(feed_tables_checked(x, g)) by {
        assert(s.state_holds());
        s.lemma_feed_tables_checked();
    }
    assert forall|n: int| 0 <= n <= k && n < r.invocations.len() implies ((
    #[trigger] j.kinds[n]) matches SubmittedAs::Tokens(bt) ==> runs_none(bt) || bt.wf()
        && block_read(x.raw, r, n, sent(n), bt) && fed_as_linked(
        r.step_graph,
        j.step_schema,
        batch_steps(bt.den(), bt.den().len() as int),
        (j.prev)(n),
        sent(n).made,
    ) && (j.step_schema.values@.len() > 0 ==> batch_tokens_match_step_graph(
        r.step_graph,
        j.step_schema,
        batch_steps(bt.den(), bt.den().len() as int),
        sent(n).made,
    )) && groups_ground(
        r.step_graph,
        j.step_schema,
        batch_steps(bt.den(), bt.den().len() as int),
        sent(n).made,
    )) by {
        if let SubmittedAs::Tokens(bt) = j.kinds[n] {
            assert(named_as(h.lists.2[n], n, h.kinds[n], kept_for(h, n)));
            lemma_named_lines(h.lists.2[n], n, h.kinds[n], kept_for(h, n));
            // A copy is one batched request that runs no step: its names alone say all that is
            // asked.
            if h.kinds[n] is Copies {
                assert(runs_none(bt));
            } else {
                assert(feed_table_valid_for_block(x, g, n, given(n).0, given(n).1)) by {
                    reveal(feed_tables_checked);
                    assert(x.kinds[n] is Tokens && feed_table_checked(x, g, n));
                    let (m, block) = choose|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
                        feed_table_valid_for_block(x, g, n, m, block);
                    let o = (m, block);
                    assert(feed_table_valid_for_block(x, g, n, o.0, o.1));
                }
                lemma_feed_block_read(s, w, k, ck, n, bt, given(n));
                lemma_feed_block_linked(s, w, k, ck, n, bt, given(n));
                assert(x.lists.2[n].plan < x.opened.len()) by {
                    reveal(written_right);
                    assert(record_written(x, n));
                    reveal(record_written);
                }
                assert(steps_in_turn(r)) by {
                    assert(s.run_holds(w));
                    reveal(ExecutionState::run_holds);
                    reveal(outputs_right);
                    lemma_stitched_turns(w, s.links(), s.later());
                }
                lemma_rows_in_run(r, n, bt, kept_for(h, n));
                lemma_groups_ground(
                    s,
                    w,
                    k,
                    ck,
                    n,
                    (batch_steps(bt.den(), bt.den().len() as int), sent(n).made),
                );
            }
        }
    }
    assert forall|n: int, u: int|
        0 <= n <= k && n < r.invocations.len() && 0 <= u < r.invocations[n].units.len() implies (
    #[trigger] r.invocations[n].units[u]).events.len() > 0 by {
        lemma_finished_invocations(w.d, r, k);
        assert(invocation_physical(w.d, r.invocations[n]));
        assert(invocation_shape_ok(w.d, r.invocations[n])) by {
            reveal(invocation_physical);
        }
    }
    lemma_feeds_held(h.fixed_at_startup.sem.codecs, x.raw, r, j, k, sent);
    lemma_feeds_lines(h, w.d, r, k);
}

} // verus!
