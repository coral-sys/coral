//! **A copy and a step that share a page which one of them writes are joined by a chain of waits**
//! (`pages_waited`), from the session's invariant and the trust assumptions about what ran.
//!
//! The proof has five parts, each with its own source, and they meet here over one list,
//! `pages_named`:
//!
//! - The path gives which record waits for which (`waits_for_seen_records`).
//! - The pools and the transfers give that a page is reused only after its last writer
//!   (`seen_before_shared`).
//! - A copy's numbers give where its bytes lie (`copy_in_pages`).
//! - A step's tables give where its bytes lie (`steps_in_pages`).
//! - The stores give that no two pages share a byte (`pages_apart`).
//!
//! The proof may not use that no two calls race, nor `unfinished_physical`, nor what rests on them,
//! since this line serves to prove them.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::{
    pages_named::{own_bytes, pages_named},
    pages_seen::{lemma_seen_before_shared, pages_seen},
    steps::lines::{startup_facts, read_at},
};
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::{
    copy_bytes::lemma_cross_stream_one_is_copy,
    copy_session::{ground_of, lemma_ground_ready},
    lines::lemma_session_lines,
    step_names::{lemma_steps_in_pages, noted_so, op_asked, own_units::lemma_step_own},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::{
    concurrent_copies::{
        cross_stream_one_is_copy, copies_waited, copy_in_pages, lemma_copies_waited,
        lemma_pages_waited_on_one_stream, pages_waited, steps_in_pages, PageAt, PagesNamed,
    },
    session_record_facts::record_physical_facts,
    path::{
        copies_on_one::lemma_copies_on_one,
        ends_kept::lemma_path_waits_for_seen_records,
        groups::{lemma_path, lemma_state, path_holds},
    },
    producer::{open_rules, ran_physical},
    serves::{accepted, lemma_opened_duties},
    session_run::session_runs,
};
use coral_runtime_plugin::plugin::checkpoint::served::Checkpoint;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::{lemma_ops_in_plan_by_logs, parts_ordered};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::plan_edges::{facts_in_line, walk_ctx};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::Addr;
use coral_spec::serving::request::Served;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::device_assumptions::engine_duties;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{submitted_launches_ok, device_trace_logged};
use vstd::prelude::*;

verus! {

/// **The one list over which the parts meet**: what each record of the session names, and where.
/// The pools never move, so their places in the first record, the load, are their places in every
/// record.
pub(in crate::execution_state) open spec fn session_pages<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served) -> PagesNamed {
    let args = w.r.invocations[0].args;
    pages_named(s.copied(), args, own_bytes(s.copied(), args))
}

/// **What the two parts about bytes may use**: the session at a read, its startup, the engine's own
/// rules, what the GPUs and the hosts ran, and that the copies go to the copy stream, so that what
/// verified startup asks for that holds (`opened_ok::lemma_opened_copies`). That no two calls race
/// is not among them.
pub(in crate::execution_state) open spec fn read_with_copy_stream<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat, ck: Checkpoint<F>) -> bool {
    &&& read_at(s, w, k) && startup_facts(s, ck)
    &&& session_runs(s.session(), s.path.startup().served().pe(), w.d, w.r) && open_rules(
        s.session(),
        w.d,
        w.r,
    ) && ran_physical(
        s.session(),
        w.d,
        w.r,
    )
    // The engine kept its rules, so what the trust assumptions promise of each op holds of this
    // run.
    &&& engine_duties(w.d, w.r) && walk_ctx(w.d, w.r) && facts_in_line(w.d, w.r) && parts_ordered(
        w.d,
        w.r,
    )
    &&& s.path.view().sides.uses_copy_stream()
}

/// **A copy names only bytes of its own pages.**
proof fn lemma_copies_lie<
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
        read_with_copy_stream(s, w, k, ck),
    ensures
        copy_in_pages(w.d, w.r, session_pages(s, w)),
{
    let g = ground_of(s, w);
    lemma_ground_ready(s, w, k, ck);
    assert(device_trace_logged(w.d, w.r)) by {
        reveal(ran_physical);
    }
    assert(submitted_launches_ok(w.d, w.r)) by {
        reveal(open_rules);
        reveal(record_physical_facts);
    }
    lemma_ops_in_plan_by_logs(w.d, w.r);
    assert(g.named() == session_pages(s, w));
    g.lemma_copy_in_pages::<L::Kinds>();
}

/// **A step names no page's bytes but those of its batched requests' pages.**
proof fn lemma_steps_lie<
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
        read_with_copy_stream(s, w, k, ck),
    ensures
        steps_in_pages(w.d, w.r, session_pages(s, w)),
{
    // A store of the library's own has a number below 0.
    assert forall|at: (int, int), x: Addr, u: PageAt| #[trigger]
        op_asked(s, w, at, x, u) && u.0 < 0 implies noted_so(s, w, at.0, x, u) by {
        lemma_step_own(s, w, (k, ck), at, x, u);
    }
    lemma_steps_in_pages(s, w, k, ck);
}

/// **A record that shares a page with a record on the other queue comes after it**: the path makes
/// each record wait for those that were seen to end before it was submitted, and the pools and the
/// transfers give that no page is reused before its last writer is over.
proof fn lemma_sharers_wait<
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
        read_with_copy_stream(s, w, k, ck),
    ensures
        cross_stream_one_is_copy(w.d, w.r, session_pages(s, w)) && copies_waited(
            w.d,
            w.r,
            session_pages(s, w),
        ),
{
    let (p, z, args) = (s.path.view(), s.copied(), w.r.invocations[0].args);
    assert(s.run_holds(w));
    assert(path_holds(p, w.d, w.r)) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p, w.d, w.r);
    lemma_state(p, w.d);
    lemma_copies_on_one(p, w.d);
    lemma_path_waits_for_seen_records(p, w.d, w.r);
    assert(pages_seen(z, p.finished_at_submission, false) && pages_seen(
        z,
        p.finished_at_submission,
        true,
    )) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_seen_before_shared(z, p.finished_at_submission, args, own_bytes(z, args));
    lemma_cross_stream_one_is_copy(s, w, args, own_bytes(z, args));
    assert(submitted_launches_ok(w.d, w.r)) by {
        reveal(open_rules);
        reveal(record_physical_facts);
    }
    lemma_copies_waited(w.d, w.r, session_pages(s, w), p.finished_at_submission);
}

/// **A copy and a step that share a page which one of them writes are joined by a chain of waits**,
/// and each names no page but its own. When the copies stay on the steps' queue there is nothing to
/// show.
pub(in crate::execution_state) proof fn lemma_pages_lines<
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
        read_at(s, w, k),
        startup_facts(s, ck),
        open_rules(s.session(), w.d, w.r),
        ran_physical(s.session(), w.d, w.r),
    ensures
        pages_waited(w.d, w.r),
{
    let p = s.path.view();
    lemma_session_lines(s, w, k, ck);
    if p.sides.uses_copy_stream() {
        let (o, v) = (s.path.startup(), s.path.startup().served());
        assert(accepted::<L, R>(v, o.step_rule())
            && o.spec_opened_plans().spec_checked_checkpoint().checked::<F, L::Codecs>(
            v.model(),
            v.raw(),
            o.opened_from().load_plan,
            ck.files,
            ck.pins,
        )) by {
            reveal(startup_facts);
        }
        lemma_opened_duties::<L, R, B, K, F>(
            v,
            o.step_rule(),
            s.session(),
            (o.spec_opened_plans().spec_checked_checkpoint(), o.opened_from().load_plan, ck),
            w.r,
            k,
        );
        lemma_sharers_wait(s, w, k, ck);
        lemma_copies_lie(s, w, k, ck);
        lemma_steps_lie(s, w, k, ck);
        reveal(pages_waited);
    } else {
        assert(path_holds(p, w.d, w.r)) by {
            assert(s.run_holds(w));
            reveal(ExecutionState::run_holds);
        }
        lemma_path(p, w.d, w.r);
        lemma_state(p, w.d);
        p.sides.lemma_none_off_step_stream(w.r);
        lemma_pages_waited_on_one_stream(w.d, w.r);
    }
}

} // verus!
