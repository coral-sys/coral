//! **The two lines that the readouts give**: every collected record was seen finished, and each
//! output written down is of a step that its record ran, one output for each value. The statements
//! are in `steps`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::lines::*;
use super::super::*;
use coral_runtime_execution::session::backed::Returned;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::{
    lemma_output_step, lemma_recorded_lines, lemma_round_step, names_recorded,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_path;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::{emitted_from, emitted_right};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::lemma_written_once;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::records_seen::{entry_seen, seen_upto};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::session::emitted_once;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{entry_stream, in_invocation, logged, parts, EventRef, Run};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
use vstd::prelude::*;

verus! {

/// Every emission is read at the record that runs its step: a clause of `emission_backed`. The
/// session reads only finished records, so `emissions_backed` at the last one read gives it.
// verus-lint: allow(no-new-open-spec): one clause of emission_backed, for the run's every emission
pub(in crate::execution_state) open spec fn emitted_where_run(r: Run) -> bool {
    forall|i: int|
        0 <= i < r.emitted.len() ==> in_invocation(
            r,
            (#[trigger] r.emitted[i]).invocation as int,
            r.emitted[i].value.step,
        )
}

/// Every record up to the last collected one was seen finished: collection never passes the path's
/// `seen` (`numbers_right`).
pub(in crate::execution_state) proof fn lemma_seen_lines<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
    ensures
        seen_upto(w.d, w.r, k),
{
    let p = s.path.view();
    assert(s.run_holds(w));
    assert(path_holds(p, w.d, w.r)) by {
        reveal(ExecutionState::run_holds);
    }
    assert(s.reads.collected() <= p.finished_records) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    lemma_path(p, w.d, w.r);
    // The path saw at least as many records, and the line asks less of fewer records.
    reveal(seen_upto);
}

/// **Record `k` ended on each of its GPUs**: every part of every event of it is in that GPU's own
/// log, and at or after it, on the same queue, that log has an entry whose end was seen.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn each_part_ended(d: Deployment, r: Run, k: int) -> bool {
    forall|u: int, j: int, dev: DeviceId|
        0 <= u < r.invocations[k].units.len() && 0 <= j < r.invocations[k].units[u].events.len()
            && #[trigger] parts(
            d,
            r,
            EventRef { step: k as nat, unit: u as nat, local: j as nat },
        ).contains(dev) ==> exists|m: int, m2: int|
            #![trigger logged(r.logs, dev, m, EventRef { step: k as nat, unit: u as nat, local: j as nat }), entry_seen(r, dev, m2)]
            logged(r.logs, dev, m, EventRef { step: k as nat, unit: u as nat, local: j as nat })
                && m <= m2 && entry_stream(r.logs[dev][m2]) == entry_stream(r.logs[dev][m])
                && entry_seen(r, dev, m2)
}

/// **Copy `of.0` is over once `of.1` records are collected**: each record of it that the run has,
/// starting with the one whose number is one below the copy's, ended on each of its GPUs.
pub(in crate::execution_state) open spec fn copy_ended(
    d: Deployment,
    r: Run,
    of: (u64, u64),
) -> bool {
    forall|k: int|
        of.0 - 1 <= k < of.1 && 0 <= k < r.invocations.len() ==> #[trigger] each_part_ended(d, r, k)
}

/// **A copy is over only when each GPU's part of it has ended**: the session collected its records
/// (`poll_oldest_transfer`), the path saw the records that the session collected (`numbers_right`),
/// and for a record that it saw, it saw the end on each GPU (`seen_upto`).
pub(in crate::execution_state) proof fn lemma_copy_over<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, of: (u64, u64))
    requires
        s.holds() && s.is_run(w) && of.1 <= s.reads.collected(),
    ensures
        copy_ended(w.d, w.r, of),
{
    let n = s.reads.collected() as int;
    assert forall|k: int|
        of.0 - 1 <= k < of.1 && 0 <= k < w.r.invocations.len() implies #[trigger] each_part_ended(
        w.d,
        w.r,
        k,
    ) by {
        lemma_seen_lines(s, w, (n - 1) as nat);
        reveal(seen_upto);
        reveal(each_part_ended);
    }
}

/// Case that holds: **the two halves of a page end far apart**, and the end on each GPU was seen,
/// by the event's own entry or a later one of its queue. `e`: the event. `at`: where it is in each
/// log, with the entry that was seen.
proof fn lemma_halves_apart_ended(
    d: Deployment,
    r: Run,
    k: int,
    e: EventRef,
    at: IMap<DeviceId, (int, int)>,
)
    requires
        0 <= k < r.invocations.len() && e == (EventRef { step: k as nat, unit: 0, local: 0 })
            && r.invocations[k].units.len() == 1 && r.invocations[k].units[0].events.len() == 1,
        forall|dev: DeviceId| #[trigger]
            parts(d, r, e).contains(dev) ==> logged(r.logs, dev, at[dev].0, e) && at[dev].0
                <= at[dev].1 && entry_stream(r.logs[dev][at[dev].1]) == entry_stream(
                r.logs[dev][at[dev].0],
            ) && entry_seen(r, dev, at[dev].1),
    ensures
        each_part_ended(d, r, k),
{
    reveal(each_part_ended);
}

/// Case that is refused: **GPU `dev`'s half of a page never ended**, whatever was seen of the other
/// half. That copy is not over.
proof fn lemma_half_unseen_refused(
    d: Deployment,
    r: Run,
    of: (u64, u64),
    e: EventRef,
    dev: DeviceId,
)
    requires
        0 < of.0 <= of.1 && e.step == of.0 - 1 && e.step < r.invocations.len() && e.unit
            < r.invocations[e.step as int].units.len() && e.local
            < r.invocations[e.step as int].units[e.unit as int].events.len(),
        parts(d, r, e).contains(dev) && forall|m: int, m2: int| #[trigger]
            logged(r.logs, dev, m, e) && m <= m2 ==> !#[trigger] entry_seen(r, dev, m2),
    ensures
        !copy_ended(d, r, of),
{
    let k = e.step as int;
    assert(e == (EventRef {
        step: k as nat,
        unit: (e.unit as int) as nat,
        local: (e.local as int) as nat,
    }));
    if copy_ended(d, r, of) {
        assert(each_part_ended(d, r, k));
        reveal(each_part_ended);
        let (u, j) = (e.unit as int, e.local as int);
        let at = EventRef { step: k as nat, unit: u as nat, local: j as nat };
        assert(parts(d, r, at).contains(dev));
        let (m, m2) = choose|m: int, m2: int|
            #![trigger logged(r.logs, dev, m, at), entry_seen(r, dev, m2)]
            logged(r.logs, dev, m, at) && m <= m2 && entry_stream(r.logs[dev][m2]) == entry_stream(
                r.logs[dev][m],
            ) && entry_seen(r, dev, m2);
        assert(logged(r.logs, dev, m, e) && entry_seen(r, dev, m2));
    }
}

/// What `request_dependencies_and_leaves_valid` needs of the outputs written down. It asks nothing
/// of what a kernel computed, so `request_dependencies_and_leaves_valid` rests on physical safety
/// alone.
pub(in crate::execution_state) proof fn lemma_emitted_lines<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>, w: Served, k: nat)
    requires
        read_at(s, w, k),
    ensures
        emitted_once(w.r.emitted),
        emitted_where_run(w.r),
{
    let (p, h) = (s.path.view(), s.session());
    let done = s.reads.collected();
    assert(s.run_holds(w));
    assert(w.r.emitted == h.emitted && h.emitted == s.reads.emitted() && h.lists == p.lists) by {
        reveal(ExecutionState::is_run);
    }
    assert(readouts_holds(s.reads) && done <= p.next) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    assert(path_holds(p, w.d, w.r) && emitted_right(h, w, done) && names_right(
        h,
        w,
        p.lists.2.len(),
    )) by {
        reveal(ExecutionState::run_holds);
    }
    lemma_path(p, w.d, w.r);
    lemma_records_are(p.lists.2, w.r);
    assert(emitted_once(w.r.emitted)) by {
        lemma_written_once(s.reads);
        reveal(emitted_once);
    }
    assert forall|i: int| 0 <= i < w.r.emitted.len() implies in_invocation(
        w.r,
        (#[trigger] w.r.emitted[i]).invocation as int,
        w.r.emitted[i].value.step,
    ) by {
        let e = h.emitted[i];
        let n = e.invocation as nat;
        reveal(emitted_right);
        assert(h.emitted[i].invocation < done);
        let (q, o) = choose|q: int, o: Returned| emitted_from(h, w, h.emitted[i], q, o);
        reveal(emitted_from);
        reveal(names_right);
        assert(names_recorded(h, w.r, n));
        lemma_recorded_lines(h, w.r, n);
        // Only a record of batch tokens or of one request has an output.
        if h.kinds[n as int] is Tokens {
            lemma_output_step(h, w.r, n, n as int, o.output_index, e.value.step);
        } else {
            lemma_round_step(h, w.r, n, n as int, o.output_index, e.value.step);
        }
        assert(p.lists.2[n as int].steps == w.r.invocations[n as int].steps);
    }
}

/// No output of a run of the state is written down twice.
pub(in crate::execution_state) proof fn lemma_run_written_once<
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
        s.state_holds() && s.is_run(w),
    ensures
        emitted_once(w.r.emitted),
{
    assert(readouts_holds(s.reads)) by {
        reveal(ExecutionState::state_holds);
    }
    assert(w.r.emitted == s.reads.emitted()) by {
        reveal(ExecutionState::is_run);
    }
    lemma_written_once(s.reads);
    reveal(emitted_once);
}

} // verus!
