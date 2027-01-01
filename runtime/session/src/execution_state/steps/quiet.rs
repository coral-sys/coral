//! **The calls that submit nothing**: an admission, a wait with its reads, a delivery, an end, a
//! stop, and the engine's own calls. No record goes on the list and no step is linked, so what the
//! run is made of stays, and each clause that reads only that needs one lemma for all these calls.
//! What else a call changes is in its own file.
//!
//! | Lemma | Where | A false run that it refuses |
//! | --- | --- | --- |
//! | `lemma_quiet_run` | proved in `requests` | the table forgets a request while nothing is submitted |
//! | `lemma_quiet_engine` | proved in `first` | a policy's call leaves its own invariant false |
//! | `lemma_quiet_caught_up` | proved in `first` | a slice was taken by a record that nobody submitted |
//! | `lemma_quiet_written` | proved in `written` | a noted update leaves the list with a wait |
//! | `lemma_quiet_request_buffers` | proved in `request_buffers` | a use of a buffer part is of a record of another request once that request is admitted |
//! | `lemma_quiet_requests` | proved in `requests` | a fed row whose output is taken back at its delivery |
//! | `lemma_quiet_records` | proved in `records` | a host read logs an entry that is no event of its plan |
//! | `lemma_quiet_names` | proved in `names` | a later record's name changes while a client is admitted |
//! | `lemma_quiet_sources` | proved in `host_quiet` | a host read counts as a source that a record then writes |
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
use super::super::proved::feeds_kept::lemma_quiet_feeds;
#[cfg(verus_keep_ghost)]
use super::super::proved::written::lemma_quiet_written;
#[cfg(verus_keep_ghost)]
use super::super::proved::slots::lemma_slots_of_run;
#[cfg(verus_keep_ghost)]
use super::super::proved::request_buffers::lemma_quiet_request_buffers;
#[cfg(verus_keep_ghost)]
use super::super::proved::stitched::{
    lemma_quiet_later, lemma_quiet_noted, lemma_quiet_stitched, lemma_quiet_delivered,
};
#[cfg(verus_keep_ghost)]
use super::super::proved::own_stores::lemma_quiet_own;
#[cfg(verus_keep_ghost)]
use super::super::{
    copies_filled::call_fills_match,
    copies_held::{holds_preserved_until_seen, offload_in_flight},
    proved::copies_kept::lemma_quiet_copies,
};
#[cfg(verus_keep_ghost)]
use super::super::proved::requests::{lemma_quiet_requests, lemma_quiet_run};
#[cfg(verus_keep_ghost)]
use super::super::proved::records::lemma_quiet_records;
#[cfg(verus_keep_ghost)]
use super::super::proved::path::lemma_path_of_run;
#[cfg(verus_keep_ghost)]
use super::super::proved::names::lemma_quiet_names;
#[cfg(verus_keep_ghost)]
use super::super::proved::host_quiet::lemma_quiet_sources;
#[cfg(verus_keep_ghost)]
use super::super::proved::learned_kept::lemma_learned_turn;
#[cfg(verus_keep_ghost)]
use super::super::proved::first::{lemma_quiet_caught_up, lemma_quiet_engine};
#[cfg(verus_keep_ghost)]
use super::super::proved::values_kept::lemma_quiet_values;
#[cfg(verus_keep_ghost)]
use super::super::has_run::lemma_has_run;
use super::super::*;
use super::run::*;
#[cfg(verus_keep_ghost)]
use super::submit::run_later;
use coral_runtime_execution::session::control::OpList;
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::tables_stay;
use vstd::prelude::*;

verus! {

/// **The engine was told something of the session** (`note_broken`): its steps, pages, outputs and
/// rule are the old ones.
pub(crate) open spec fn engine_and_pages_same<O: OpList, R: StepRule<O>>(
    h0: EngineHandle<O, R>,
    h1: EngineHandle<O, R>,
) -> bool {
    // This includes the request slots' pages, with all that is in them.
    engine_same(h0, h1) && h1.pages() == h0.pages()
}

/// The engine's steps, outputs, rule and stores are the old ones. This says nothing of the request
/// slots' pages.
// verus-lint: allow(no-new-open-spec): equations of the engine's parts
pub(crate) open spec fn engine_same<O: OpList, R: StepRule<O>>(
    h0: EngineHandle<O, R>,
    h1: EngineHandle<O, R>,
) -> bool {
    &&& h1.steps() == h0.steps() && h1.outputs() == h0.outputs() && h1.rule() == h0.rule()
    &&& h1.chain_stores() == h0.chain_stores() && h1.issuer() == h0.issuer() && h1.name()
        == h0.name() && h1.states_name() == h0.states_name()
}

/// **What a call that links no step leaves as it was**: the records and what each was given, the
/// steps with their lines, the table, what the steps took in, the kinds and the buffer parts. The
/// path may have waited and read. The lineage may have let steps go or registered a request. This
/// does not say whether a request was preempted ([`quiet`] does).
#[verifier::opaque]
pub(in crate::execution_state) open spec fn quiet_beside<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    let (p0, p1, h0, h1) = (t.old.path.view(), t.new.path.view(), t.old.handle, t.new.handle);
    // The path.
    &&& path_later(p0, p1) && path_state(p1, t.new.path.startup().served().d()) && t.new.path.inv()
        && t.new.path.startup() == t.old.path.startup()
    &&& tables_stay(t.old.path.table(), t.new.path.table())
    &&& p1.lists.0 == p0.lists.0 && p1.lists.2 == p0.lists.2 && p1.tables == p0.tables && p1.next
        == p0.next
    // The engine.
    &&& h1.inv() && h1.name() == h0.name() && h1.states_name() == h0.states_name() && h1.rule()
        == h0.rule() && t.new.policy.inv(h1.name())
    &&& call_fills_match(
        t.old.copied(),
        t.old.copying,
        t.old.policy,
        t.new.policy,
    )
    // What a copy that was not collected holds is still held.
    &&& t.old.reads.collected() <= t.new.reads.collected() && holds_preserved_until_seen(
        t.old.copied(),
        (h0.pages(), offload_in_flight(t.old.policy.host_cache)),
        (h1.pages(), offload_in_flight(t.new.policy.host_cache)),
        t.new.reads.collected(),
    )
    &&& h1.steps().schema() == h0.steps().schema() && h1.steps().step_graph()
        == h0.steps().step_graph() && h1.steps().requests().steps == h0.steps().requests().steps
        && h1.steps().step_in_unit()
        == h0.steps().step_in_unit()
    // A step may have learned its token, if that was read.
    &&& learned_right(
        h1.steps(),
        t.w,
        t.old.links(),
    )
    // Each registered request is as it was: none takes in its last input token without a step.
    &&& forall|q: ReqId| #[trigger]
        h0.steps().requests().reqs.contains_key(q) ==> h1.steps().requests().reqs.contains_key(q)
            && h1.steps().requests().reqs[q] == h0.steps().requests().reqs[q]
    &&& reqs_later(h0.steps().requests(), h1.steps().requests()) && h1.taken() == h0.taken()
    &&& h1.chain_stores() == h0.chain_stores() && h1.issuer() == h0.issuer() && h1.names_stay(
        h0,
    )
    // The session's own.
    &&& t.new.kinds == t.old.kinds && t.new.table == t.old.table && t.new.took == t.old.took
        && t.new.request_buffers == t.old.request_buffers
    &&& t.new.last_picks == t.old.last_picks && t.passes_kept() && t.new.recurrent_states
        == t.old.recurrent_states && t.new.copying == t.old.copying
    &&& own_quiet(
        t.old.own,
        t.new.own,
        (t.old.reads.collected() as nat, t.new.reads.collected() as nat),
    )
    &&& t.new.session_num == t.old.session_num && t.new.intake == t.old.intake
    &&& t.old.fault is Some ==> t.new.fault == t.old.fault
}

/// **What every call that submits nothing leaves**: [`quiet_beside`], and no request was preempted.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn quiet<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    let (h0, h1) = (t.old.handle, t.new.handle);
    &&& quiet_beside(
        t,
    )
    // A new request was admitted, so it is no later run, and nothing was delivered to it before.
    &&& forall|q: ReqId| #[trigger]
        h1.steps().requests().reqs.contains_key(q) ==> h0.steps().requests().reqs.contains_key(q)
            || t.new.delivery.emitter().submitted().contains_key(q)
            && h1.steps().requests().reqs[q].delivered.len()
            == 0
        // No request was preempted, and the emitter is the same one.
    &&& t.new.runs == t.old.runs && h1.outputs().client_by_later_run()
        == h0.outputs().client_by_later_run() && t.new.delivery.emitter().extends(
        &t.old.delivery.emitter(),
    )
    // What was delivered stays.
    &&& t.old.delivery.history().is_prefix_of(t.new.delivery.history())
}

/// **The run has the same steps and records.** Only more outputs may have been written down.
#[verifier::opaque]
pub(crate) open spec fn same_steps_run(w: Served, w2: Served) -> bool {
    &&& w2.d == w.d && w2.sem == w.sem && w2.m == w.m
    &&& w2.r.step_graph == w.r.step_graph && w2.r.ingress == w.r.ingress && w2.r.engine_fed
        == w.r.engine_fed && w2.r.weights == w.r.weights
    &&& w2.r.invocations.len() == w.r.invocations.len() && w.r.emitted.is_prefix_of(w2.r.emitted)
}

// ---------------------------------------------------------------- The joins
/// **What a call that submits nothing shows of its own clauses**, without a run.
pub(in crate::execution_state) open spec fn own_state<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>) -> bool {
    let (p, emit, stopped) = (s.path.view(), s.delivery.emitter(), s.fault is Some);
    &&& readouts_holds(s.reads) && numbers_right(s.reads, p, stopped) && places_named(s.reads)
    &&& notes_ran(s.reads, s.ran()) && begun_right(s.begun@, s.table@, emit, stopped)
    &&& owed_right(s.reads, s.kinds@, p.lists.2, p.opened.0.spec_plans())
    &&& ends_right(s.ends@, emit, s.reads.waits())
    &&& watermark_right(s.handle, s.reads.collected(), stopped) && queue_right(
        s.intake,
        emit,
        s.handle,
        s.path.startup().spec_rule_index(),
    )
    &&& places_right(emit, s.reads.waits(), stopped) && requests_admitted(emit, s.handle, s.later())
        && gave_right(s.gave@, s.reads, s.handle)
}

/// **The same, of every run of the state after the call.**
pub(in crate::execution_state) open spec fn own_runs<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    forall|w2: Served| #[trigger]
        t.new.is_run(w2) && same_steps_run(t.w, w2) && run_later(t.w, w2) ==> {
            &&& emitted_right(t.new.session(), w2, t.new.reads.collected())
            &&& outputs_right(
                t.new.reads,
                SeenOutputs {
                    served: t.new.stitched(w2),
                    links: t.new.links(),
                    schema: t.new.handle.steps().schema(),
                },
            )
            &&& delivery_right(t.new.delivery, t.new.handle, t.new.stitched(w2))
        }
}

/// The clauses without a run, from the call's own and the lemmas of `proved/` for a call that
/// submits nothing.
pub(in crate::execution_state) proof fn lemma_quiet_state<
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
        quiet(t),
        own_state(t.new),
    ensures
        t.new.state_holds(),
{
    assert(quiet_beside(t)) by {
        reveal(quiet);
    }
    lemma_quiet_engine::<P, L, R, F, B, K, W>(t);
    lemma_quiet_written::<P, L, R, F, B, K, W>(t);
    lemma_quiet_feeds::<P, L, R, F, B, K, W>(t);
    lemma_quiet_request_buffers::<P, L, R, F, B, K, W>(t);
    lemma_quiet_own::<P, L, R, F, B, K, W>(t);
    lemma_quiet_copies::<P, L, R, F, B, K, W>(t);
    lemma_quiet_values::<P, L, R, F, B, K, W>(t);
    lemma_quiet_later::<P, L, R, F, B, K, W>(t);
    lemma_quiet_delivered::<P, L, R, F, B, K, W>(t);
    lemma_quiet_noted::<P, L, R, F, B, K, W>(t);
    if t.new.fault is None {
        lemma_quiet_caught_up::<P, L, R, F, B, K, W>(t);
    }
    reveal(quiet);
    reveal(quiet_beside);
    assert(pass_positions_by_passes(t.new.handle, t.new.kinds@)) by {
        reveal(ExecutionState::state_holds);
        reveal(engine_right);
        super::super::proved::pass_names::lemma_names_stay(t.old.handle, t.new.handle);
        super::super::proved::pass_names::lemma_rows_go_on(
            (t.old.handle, t.new.handle),
            (t.old.kinds@, t.new.kinds@),
            None,
        );
    }
    // The plans are the ones that were opened, so the list of kept outputs is still what the
    // records left.
    coral_runtime_execution::session::path::calls::given::lemma_later_parts(
        t.old.path.view(),
        t.new.path.view(),
    );
    assert(tables_vouched(t.new.path.table(), t.new.handle.issuer())) by {
        reveal(ExecutionState::state_holds);
        reveal(tables_vouched);
    }
    reveal(ExecutionState::state_holds);
}

/// **The invariant after a call that submits nothing**, from the call's own clauses, of one run
/// `w2` of the state after it.
pub(in crate::execution_state) proof fn lemma_quiet_holds<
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
        quiet(t),
        t.new.state_holds(),
        t.old.reads.emitted().is_prefix_of(t.new.reads.emitted()),
        emitted_right(t.new.session(), t.w2, t.new.reads.collected()),
        outputs_right(t.new.reads, t.seen()),
        delivery_right(t.new.delivery, t.new.handle, t.new.stitched(t.w2)),
    ensures
        t.new.holds(),
{
    let (new, w2) = (t.new, t.w2);
    let (p, d) = (new.path.view(), new.path.startup().served().d());
    assert(path_state(p, d) && w2.d == d && is_run_of_path(p, w2.d, w2.r)) by {
        reveal(ExecutionState::state_holds);
        reveal(ExecutionState::is_run);
    }
    assert(quiet_beside(t)) by {
        reveal(quiet);
    }
    lemma_path_of_run::<B, K>(p, w2.d, w2.r);
    lemma_quiet_run::<P, L, R, F, B, K, W>(t);
    lemma_quiet_stitched::<P, L, R, F, B, K, W>(t, w2);
    lemma_quiet_requests::<P, L, R, F, B, K, W>(t);
    lemma_quiet_records::<P, L, R, F, B, K, W>(t);
    assert(path_later(t.old.path.view(), p) && p.lists.2 == t.old.path.view().lists.2 && w2.d
        == t.w.d) by {
        reveal(quiet);
        reveal(quiet_beside);
        reveal(same_steps_run);
    }
    lemma_learned_turn::<P, L, R, F, B, K, W>(t);
    super::super::proved::written::lemma_quiet_goes_on::<P, L, R, F, B, K, W>(t);
    super::super::proved::records_upload::past::lemma_turn_kept::<P, L, R, F, B, K, W>(t);
    lemma_quiet_names::<P, L, R, F, B, K, W>(t);
    lemma_slots_of_run::<P, L, R, F, B, K, W>(new, w2);
    lemma_quiet_sources::<P, L, R, F, B, K, W>(t);
    assert(new.run_holds(w2)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_holds_from_one::<P, L, R, F, B, K, W>(new, w2);
}

/// **The invariant after a call that needs one lemma for all its own clauses**: a loss, a drop, an
/// end, a refused delivery, or a call of the engine.
pub(in crate::execution_state) proof fn lemma_small_holds<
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
        quiet(t) && t.new.grew(&t.old),
        own_state(t.new) && own_runs(t),
    ensures
        t.new.holds(),
{
    lemma_quiet_state::<P, L, R, F, B, K, W>(t);
    lemma_has_run(t.new);
    let w2 = choose|w2: Served| #[trigger] t.new.is_run(w2);
    let t2 = SessionTransition { w2, ..t };
    assert(quiet(t2)) by {
        reveal(quiet);
        reveal(quiet_beside);
    }
    assert(quiet_beside(t2)) by {
        reveal(quiet);
    }
    lemma_quiet_run::<P, L, R, F, B, K, W>(t2);
    lemma_quiet_holds::<P, L, R, F, B, K, W>(t2);
}

} // verus!
