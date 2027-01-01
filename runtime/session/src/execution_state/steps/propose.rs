//! **What a pass shows of each clause** ([`passed_out`]): one record of a plan that only proposes
//! went out, or failed. It links no step, takes no cell, touches no store of the library's own
//! kinds, and owes nobody an output. A record that copies what a request left (`CopyOf`) goes out
//! in the same way. It differs in its names, and it has no block. So all that the engine and the
//! clients have is as it was, except for what a copy brings back. What is new is one record on the
//! path's list, its place among those in flight, and its name.
//!
//! For what it does not change, it is one turn with the calls that submit nothing. The lists are
//! longer, so the clauses that read the records need a lemma of their own here, as after a
//! submission.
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
use super::super::proved::pass_names::{names_beside, pages_beside};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::quiet::engine_same;
use super::run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::submit::{
    copy::copy_gives,
    pass::{pass_gives, pass_made},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    counted, in_session::named_run, batched_requests_in_step_graph, runs_none, staged::ends_staged,
};
use coral_runtime_execution::session::path::calls::InvocationSteps;
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::frame_names;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::unit_restore::InvocationHeader;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::page_copies::position_by_param_only;
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use super::super::copies_filled::host_cache_same;
#[cfg(verus_keep_ghost)]
use super::super::{
    copies_held::{declared_offload_held, takes_none, offload_in_flight},
    offload_has_no_writers::offload_writers_seen,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::offload_plans::{restores_one, RestorePlan};
use super::super::copies_written::*;
use coral_runtime_execution::session::path::view::PathTables;
use coral_runtime_execution::session::path::PathFault;
use coral_runtime_execution::session::readouts::notes::InFlight;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::plain::plain_checked;
use coral_runtime_table_checks::staged_facts::record_check::plain::PlainCheckInputs;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{restores_one_state, records_longer, RestoredStateAt};
#[cfg(verus_keep_ghost)]
use coral_runtime_request_state::request_cells::{states::state_cells, states_seen::units_since};
#[cfg(verus_keep_ghost)]
use super::super::proved::copies_kept::with_restore_applied;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::prefix_cache::transfers::copy_was_restored;
use coral_runtime_execution::session::control::prefix_cache::transfers::RestoreContents;
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::CellContents;

verus! {

/// A record that copies, as its call has it in hand.
pub(crate) ghost struct CopyOf {
    /// Its integers, all of the plan's.
    pub(crate) ints: Seq<i64>,
    /// The request, whose steps it names: one batched request that runs none.
    pub(crate) batch: Batch,
    /// What it brings back into the request slot of the request. `None`: it copies out, and the
    /// pages stay as they are.
    pub(crate) back: Option<RestoreContents>,
}

impl CopyOf {
    /// Its steps, none, and its names.
    pub(crate) open spec fn steps(self) -> InvocationSteps {
        InvocationSteps { steps: Seq::empty(), names: frame_names(self.batch.den(), StepId(0)) }
    }

    /// What it says of itself.
    pub(crate) open spec fn said(self, plan: int) -> CopySaid {
        InvocationHeader { plan, ints: ints_den(self.ints), names: self.steps().names }
    }
}

/// One pass, as its call has it in hand when the path has answered. `copy`: the record copies, and
/// then `made` and `block` say nothing.
pub(crate) ghost struct Passing {
    /// Its plan.
    pub(crate) plan: usize,
    /// What its block was checked for.
    pub(crate) made: PlainCheckInputs,
    /// How many steps the run has.
    pub(crate) ran: u64,
    /// The block.
    pub(crate) block: Seq<u8>,
    /// The table state before the call and after it.
    pub(crate) tables: (PathTables, PathTables),
    /// What the path answered.
    pub(crate) r: Result<(), PathFault>,
    /// What it copies, if it does.
    pub(crate) copy: Option<CopyOf>,
}

impl Passing {
    /// What the record is noted as.
    pub(crate) open spec fn kind(self) -> SubmittedAs {
        match self.copy {
            Some(c) => SubmittedAs::Copies(c.batch),
            None => SubmittedAs::Proposes,
        }
    }

    /// What it brings back, if it does.
    pub(crate) open spec fn back(self) -> Option<RestoreContents> {
        match self.copy {
            Some(c) => c.back,
            None => None,
        }
    }
}

/// The records of plan `plan` find nothing in the host's memory, so they bring nothing back.
// verus-lint: allow(no-new-open-spec): one form that no fact of the plan has
pub(crate) open spec fn restores_none(d: DeploymentData, plan: int) -> bool {
    forall|y: int|
        0 <= y < d.plans@[plan].entry@.len() ==> !position_by_param_only(
            #[trigger] d.plans@[plan].entry@[y],
        )
}

/// A record that copies is one batched request of the lineage, and its integers count that it runs
/// no step.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn copy_named<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, c: CopyOf) -> bool {
    let (steps, kind) = (s.handle.steps(), SubmittedAs::Copies(c.batch));
    &&& c.batch.wf() && runs_none(c.batch) && batched_requests_in_step_graph(
        steps.step_graph(),
        steps.schema(),
        kind,
    ) && ends_staged(steps.step_graph(), s.links(), kind)
    &&& forall|p: nat|
        counted((#[trigger] (named_run(s.session()).param_names)(p)), ints_den(c.ints), kind)
}

/// **A record that copies out can go out next**: each page and state that it copies is the
/// request's (`copy_fits`), and it brings nothing back.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn copy_ready<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, plan: int, c: CopyOf) -> bool {
    let n = s.path.view().lists.2.len() as int;
    &&& copy_named(s, c) && copy_fits(s.copied(), n, c.said(plan)) && restores_none(
        s.path.view().opened.1.raw,
        plan,
    )
    // The mover's request slot holds each page that it takes until the end of its transfer is told.
    &&& declared_offload_held(
        s.copied(),
        s.handle.pages(),
        offload_in_flight(s.policy.host_cache),
        n,
        c.said(plan),
        false,
    ) && declared_offload_held(
        s.copied(),
        s.handle.pages(),
        offload_in_flight(s.policy.host_cache),
        n,
        c.said(plan),
        true,
    )
    // The records that wrote one of them are over.
    &&& offload_writers_seen(s.copied(), c.said(plan), s.collected())
}

/// **The record of a restore from host memory is right.** With what the pools and the stores took
/// by it, all that the record says is the request's. If the session has no fault, each value that
/// it restores was left by one listed copy (`restored_values_were_offloaded`).
#[verifier::opaque]
pub(in crate::execution_state) open spec fn restore_submitted_right<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, plan: int, c: CopyOf) -> bool {
    let n = t.old.path.view().lists.2.len() as int;
    &&& copy_named(t.old, c) && copy_fits(with_restore_applied(t.old, t.new), n, c.said(plan))
        && takes_none(t.old.path.view().opened.1.raw, plan)
    &&& c.back matches Some(m) ==> {
        &&& exists|b: RestorePlan| #[trigger]
            restores_one(t.old.copying.over(), t.old.copying.plans(), b, m.page_store) && b.plan
                == plan
            // A state comes alone, and a page belongs to one store.
        &&& (m.recurrent_state is Some) == (m.page_store is None)
    }
    &&& t.new.fault is None ==> restored_values_were_offloaded(t.new.copied(), n, c.said(plan))
}

/// **What the engine has after a pass, or after a copy** (`back`: what it brings back). It learns
/// at most that the session stopped. But a copy back is in the request slots' pages as record
/// `n + 1` (they count from 1, and `n` is its number on the path's list), and the table of the
/// copies in flight has it. So the pages and the policy are different then, and the store of the
/// states sees the units as they are after it. What that store saw before was all that the units
/// held then.
// verus-lint: allow(no-new-open-spec): one of two lists of equations, which each lemma of the turn takes by its case
pub(in crate::execution_state) open spec fn engine_after_pass<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, back: Option<RestoreContents>) -> bool {
    let (h0, h1) = (t.old.handle, t.new.handle);
    match back {
        // The pages may differ in the names of their positions: a pass names itself there.
        None => pages_beside(h0, h1) && t.new.policy == t.old.policy && t.new.recurrent_states
            == t.old.recurrent_states,
        Some(c) => {
            &&& copy_was_restored(h0, h1, c, (t.old.kinds@.len() + 1) as u64) && t.old.kinds@.len()
                < u64::MAX && h1.names_stay(h0)
            &&& units_since(t.old.recurrent_states.seen(), h0.pages().units())
            &&& t.new.policy.inv(h1.name()) && host_cache_same(
                t.old.policy.host_cache,
                t.new.policy.host_cache,
            ) && t.new.recurrent_states.name() == t.old.recurrent_states.name()
                && t.new.recurrent_states.seen() == h1.pages().units()
        },
    }
}

/// **What the stores of the library's own kinds have after it**: one entry each. A record that
/// brings no state back touches none of them. One that does leaves one state in one of them, and
/// all of them follow the units as they are after it.
// verus-lint: allow(no-new-open-spec): equations of the stores' parts, which each lemma of the turn reads
pub(in crate::execution_state) open spec fn library_stores_after_pass<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, back: Option<RestoreContents>) -> bool {
    let (a, b) = (t.old.own, t.new.own);
    &&& (a.right() ==> b.right()) && b.plans() == a.plans() && b.drivers().units()
        == a.drivers().units() && records_longer(a.records(), b.records())
    &&& forall|n: u64| #[trigger]
        b.drivers().frontiers_at_most(n) == a.drivers().frontiers_at_most(n)
    &&& b.recorded_actions().len() == a.recorded_actions().len() + 1 && forall|j: int|
        0 <= j < a.recorded_actions().len() ==> #[trigger] b.recorded_actions()[j]
            == a.recorded_actions()[j]
    &&& if back is Some && back->0.recurrent_state is Some {
        &&& t.new.recurrent_states.seen() matches Some(u) ==> b.follows(state_cells(u))
        &&& b.recorded_actions().last() matches Some(x) && exists|at: RestoredStateAt| #[trigger]
            restores_one_state::<DriverListOf<L>>(x, b.drivers().units(), at) && at.unit
                == back->0.moves.last().device_place
    } else {
        b.recorded_actions().last() is None && forall|x: CellContents| #[trigger]
            a.follows(x) ==> b.follows(x)
    }
}

/// The pass is on the path's list, whole or in part.
pub(in crate::execution_state) open spec fn pass_listed<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>) -> bool {
    t.new.path.view().lists.2.len() == t.old.path.view().lists.2.len() + 1
}

/// **The path took the pass**: a block that was checked by the facts of a plan of its own kind, and
/// one more record.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn pass_sent<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing) -> bool {
    let (p0, p1) = (t.old.path.view(), t.new.path.view());
    &&& s.plan < p0.opened.0.spec_plans().len() && s.tables == (
        t.old.path.table(),
        t.new.path.table(),
    )
    &&& match s.copy {
        None => {
            &&& p0.opened.0.spec_plans()[s.plan as int].spec_plan_invocation_kind() is Proposes
                && plain_checked(s.block, s.made) && pass_made(p0, s.plan as int, s.made)
            &&& pass_gives(
                (p0, p1),
                s.tables,
                (s.plan as int, s.made.params, (s.made.plan.places.parts@, s.block)),
                s.r,
            )
        },
        Some(c) => {
            &&& p0.opened.0.spec_plans()[s.plan as int].spec_plan_invocation_kind() is Copies
            &&& if c.back is None {
                copy_ready(t.old, s.plan as int, c)
            } else {
                restore_submitted_right(t, s.plan as int, c)
            }
            &&& copy_gives((p0, p1), s.tables, (s.plan as int, c.ints, c.steps()), s.r)
        },
    }
    &&& path_state(p1, t.new.path.startup().served().d()) && t.new.path.inv()
        && t.new.path.startup() == t.old.path.startup()
}

/// **What a pass did, or a record that copies**, after an Ok and after a failure. The readouts have
/// it in flight, and it owes nothing. The engine learns at most that the session stopped, except
/// for what a copy brings back (`engine_after_pass`). The session notes what the record is.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn passed_out<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing) -> bool {
    let (a, b) = (t.old.reads, t.new.reads);
    &&& t.old.fault is None && t.new.fault is Some == (s.r is Err) && pass_sent(t, s)
    &&& t.new == (ExecutionState {
        path: t.new.path,
        reads: b,
        handle: t.new.handle,
        own: t.new.own,
        kinds: t.new.kinds,
        fault: t.new.fault,
        policy: t.new.policy,
        recurrent_states: t.new.recurrent_states,
        ..t.old
    })
    // The engine, and the stores of the library's own kinds.
    &&& t.new.handle.inv() && engine_same(t.old.handle, t.new.handle) && engine_after_pass(
        t,
        s.back(),
    ) && library_stores_after_pass(t, s.back()) && t.new.handle.broken() == (
    s.r is Err)
    // After a pass that went out, positions of the pages may name its record. No other name is new.
    &&& names_beside(
        t.old.handle,
        t.new.handle,
        if s.copy is None && s.r is Ok {
            Some((t.old.kinds@.len() + 1) as nat)
        } else {
            None
        },
    )
    // What it is, once it is on the list.
    &&& t.new.kinds@ == if pass_listed(t) {
        t.old.kinds@.push(s.kind())
    } else {
        t.old.kinds@
    }
    // Its entry among the records in flight. After a failure the readouts are the old ones.
    &&& readouts_holds(b) && if s.r is Ok {
        &&& b.flights() == a.flights().push(
            InFlight { output_count: 0, plan: Some(s.plan), steps_through: s.ran },
        ) && s.ran as nat == t.old.ran() && b.next_record() == a.next_record() + 1
        &&& b.owed() == a.owed() && b.waits() == a.waits() && b.notes() == a.notes()
            && b.collected() == a.collected() && b.ready() == a.ready()
        &&& b.emitted() == a.emitted() && b.next_number() == a.next_number()
        &&& forall|x: u64| #[trigger] b.output(x) == a.output(x)
        &&& forall|x: u64| #[trigger] b.given(x) == a.given(x)
        &&& forall|k: u64, n: nat| #[trigger] b.number_at_place(k, n) == a.number_at_place(k, n)
    } else {
        b == a
    }
}

/// Case: a pass that owes an output is refused, so none of its tokens can reach a client through
/// the readouts.
proof fn lemma_owing_pass_refused<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        s.r is Ok && t.new.reads.owed().len() > t.old.reads.owed().len(),
    ensures
        !passed_out(t, s),
{
    reveal(passed_out);
}

/// Case: a pass that links a step is refused.
proof fn lemma_linking_pass_refused<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.new.handle.steps() != t.old.handle.steps(),
    ensures
        !passed_out(t, s),
{
    reveal(passed_out);
}

} // verus!
