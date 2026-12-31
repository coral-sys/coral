//! **What is known of a run whose GPU has two queues**, one for the steps (`sides::STEPS`) and one
//! for the copies (`sides::COPY_QUEUE`): the facts that stand in for "a log has one queue".
//!
//! One queue orders any two of its entries. Where a log has two queues, an entry is ordered only
//! with those of its own, so a proof has to say which queue it means. Five facts let it:
//!
//! - no record is on both (`records_on_one`);
//! - what is on the copies' queue is one copy by the driver, which states no fact and needs none
//!   (`copies_plain`);
//! - where something runs on the copies' queue, each event of each plan is one launch
//!   (`copy_stream_needs_lone_launches`), so it has one part and no half of it can run before the
//!   rest;
//! - a host has one queue (`host_logs_ops`);
//! - the core's own three questions about streams then have their answer (`lemma_two_streams`).
//!
//! **The proof covers at most two queues of a GPU. That is a limit of the proof, not a rule of
//! devices.** A GPU can run more streams than two, and copies out and copies back could have one
//! each. The rules of the core that are used here speak of two (`at_most_two_streams`), and
//! `record::queue_of` knows two numbers. A third stream needs a rule in the core that says what may
//! run beside what on it, and these five facts for it as well.
//!
//! Verified startup decides once whether the copies go to a queue of their own
//! (`Sides::uses_copy_stream`). Where they do not, nothing is on that queue
//! (`Sides::lemma_none_off_step_stream`), and each fact about it holds trivially.
#[cfg(verus_keep_ghost)]
use {
    super::parts::{lemma_gpu_part_logged, log_on_queues, logs_on_streams, on_queues},
    crate::runner::sides::{COPY_QUEUE, STEPS},
    coral_theorems::execution::run::plan_edges::{
        facts_in_line, lemma_logged_part, reads_a_fact, walk_ctx,
    },
    coral_theorems::execution::run::*,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::memory::DeviceId,
    coral_spec::execution::run::host_static::joints_ordered,
    coral_spec::execution::run::past_run::ev_of,
    coral_spec::execution::run::*,
};
use vstd::prelude::*;

mod controls;

verus! {

/// Entry `s` starts something, and is not on the steps' queue.
// verus-lint: allow(no-new-open-spec): the form by which every fact here tells the two apart
pub open spec fn off_step_stream(s: Submission) -> bool {
    !(s is Saw) && entry_stream(s) != Some(STEPS as nat)
}

/// **No record is on both queues of a GPU**: a record that copies has copies alone
/// (`between::one_queue_each`).
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the logs; a proof reveals it
#[verifier::opaque]
pub open spec fn records_on_one(r: Run) -> bool {
    forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef| #[trigger]
        logged(r.logs, dev, n1, e1) && #[trigger] logged(r.logs, dev, n2, e2) && e1.step == e2.step
            ==> entry_stream(r.logs[dev][n1]) == entry_stream(r.logs[dev][n2])
}

/// Two parts of one record on one log are on one queue of it.
pub proof fn lemma_record_queue(r: Run, dev: DeviceId, n: (int, int), e: (EventRef, EventRef))
    requires
        records_on_one(r),
        logged(r.logs, dev, n.0, e.0) && logged(r.logs, dev, n.1, e.1),
        e.0.step == e.1.step,
    ensures
        entry_stream(r.logs[dev][n.0]) == entry_stream(r.logs[dev][n.1]),
{
    reveal(records_on_one);
}

/// **A host's log holds `Op`s and `Saw`s only**, no replay, so one entry holds one occurrence; and
/// its `Op`s are on one queue, since a host has no other.
// verus-lint: allow(no-new-open-spec): opaque: the host sides' conclusion; a proof reveals it
#[verifier::opaque]
pub open spec fn host_logs_ops(d: Deployment, r: Run) -> bool {
    forall|x: DeviceId, n: int|
        is_host(d.devices, x) && r.logs.contains_key(x) && 0 <= n < r.logs[x].len() ==> ((
        #[trigger] r.logs[x][n]) is Op && entry_stream(r.logs[x][n]) == Some(STEPS as nat))
            || r.logs[x][n] is Saw
}

/// Two entries of a host that hold occurrences are on one queue.
pub proof fn lemma_host_owner_queue(
    d: Deployment,
    r: Run,
    h: DeviceId,
    n: (int, int),
    e: (EventRef, EventRef),
)
    requires
        host_logs_ops(d, r),
        is_host(d.devices, h),
        logged(r.logs, h, n.0, e.0) && logged(r.logs, h, n.1, e.1),
    ensures
        entry_stream(r.logs[h][n.0]) == entry_stream(r.logs[h][n.1]),
{
    reveal(host_logs_ops);
    reveal(entry_has);
    assert((r.logs[h][n.0] is Op || r.logs[h][n.0] is Saw) && (r.logs[h][n.1] is Op
        || r.logs[h][n.1] is Saw));
}

/// One entry of a host's log holds one occurrence.
pub proof fn lemma_host_entry_one(
    d: Deployment,
    r: Run,
    h: DeviceId,
    n: int,
    e: (EventRef, EventRef),
)
    requires
        host_logs_ops(d, r),
        is_host(d.devices, h),
        logged(r.logs, h, n, e.0) && logged(r.logs, h, n, e.1),
    ensures
        e.0 == e.1,
{
    reveal(host_logs_ops);
    reveal(entry_has);
    assert(r.logs[h][n] is Op || r.logs[h][n] is Saw);
}

/// **Two events of one record that each launch more than once and share a device are ordered by its
/// plan** (`joints_ordered`).
pub proof fn lemma_joints_planned(d: Deployment, r: Run, e: EventRef, e2: EventRef, dev: DeviceId)
    requires
        joints_ordered(d),
        is_event(d, r, e) && is_event(d, r, e2),
        e.step == e2.step && e != e2,
        event_of(d, r, e).launches.len() > 1 && event_of(d, r, e2).launches.len() > 1,
        parts(d, r, e).contains(dev) && parts(d, r, e2).contains(dev),
    ensures
        plan_ordered(d, r, e, e2),
{
    let q = r.invocations[e.step as int].plan;
    assert(events_meet(d.plans[q as int].frame, event_of(d, r, e), event_of(d, r, e2))) by {
        reveal(events_meet);
        reveal(share_card);
        assert(launched_on(event_of(d, r, e), dev) && may_touch(event_of(d, r, e2), dev));
    }
    assert(plan_event(d, q, e.unit as int, e.local as int) && plan_event(
        d,
        q,
        e2.unit as int,
        e2.local as int,
    ));
    assert((e.unit as int, e.local as int) != (e2.unit as int, e2.local as int));
    reveal(joints_ordered);
    reveal(plan_ordered);
}

/// **What is on the copies' queue is a copy by the driver**, which nothing in memory steers. Its
/// event states no integer fact at its end and needs none that reads memory.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the logs; a proof reveals it
#[verifier::opaque]
pub open spec fn copies_plain(d: Deployment, r: Run) -> bool {
    forall|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && !is_host(d.devices, dev) && 0 <= n < r.logs[dev].len()
            && off_step_stream(#[trigger] r.logs[dev][n]) ==> {
            &&& may_use_copy_stream(d, r, dev, r.logs[dev][n])
            &&& event_of(d, r, r.logs[dev][n]->Op_at).int_post.len() == 0 && !reads_a_fact(
                d,
                r,
                r.logs[dev][n]->Op_at,
            )
        }
}

/// **Every event of every plan is one launch.** So it has one part, and an event that is in no
/// trace has stored nothing.
// verus-lint: allow(no-new-open-spec): opaque: one quantifier over the plans; a proof reveals it
#[verifier::opaque]
pub open spec fn lone_launches(d: Deployment) -> bool {
    forall|q: nat, u: int, j: int| #[trigger]
        plan_event(d, q, u, j) && q < d.plans.len() ==> contract_of(
            d,
            q,
            u,
        ).events[j].launches.len() == 1
}

/// **Where something runs on the copy stream, each event is one launch.** Verified startup checks
/// this of a deployment with one GPU that has a plan which copies (`path::copies_on_one`).
// verus-lint: allow(no-new-open-spec): opaque: one implication; a proof reveals it
#[verifier::opaque]
pub open spec fn copy_stream_needs_lone_launches(d: Deployment, r: Run) -> bool {
    (exists|dev: DeviceId, n: int|
        r.logs.contains_key(dev) && !is_host(d.devices, dev) && 0 <= n < r.logs[dev].len()
            && off_step_stream(#[trigger] r.logs[dev][n])) ==> lone_launches(d)
}

/// What a log holds is a part of an event of the records.
pub proof fn lemma_logged_event(d: Deployment, r: Run, dev: DeviceId, n: int, e: EventRef)
    requires
        submitted_launches_ok(d, r),
        logged(r.logs, dev, n, e),
    ensures
        is_event(d, r, e) && parts(d, r, e).contains(dev),
{
    lemma_logged_part(d, r, dev, n, e);
    reveal(entry_has);
    match r.logs[dev][n] {
        Submission::Replay { launches, .. } => {
            let j = choose|j: int| 0 <= j < launches.len() && (#[trigger] launches[j]).0 == e;
            assert(is_event(d, r, launches[j].0));
        },
        _ => {},
    }
}

/// Of two entries on different queues of a GPU, one is on the copy stream.
pub proof fn lemma_one_off_step_stream(
    r: Run,
    dev: DeviceId,
    n1: int,
    n2: int,
    e1: EventRef,
    e2: EventRef,
)
    requires
        logs_on_streams(r),
        logged(r.logs, dev, n1, e1) && logged(r.logs, dev, n2, e2),
        entry_stream(r.logs[dev][n1]) != entry_stream(r.logs[dev][n2]),
    ensures
        off_step_stream(r.logs[dev][n1]) || off_step_stream(r.logs[dev][n2]),
{
    reveal(entry_has);
}

/// **What the core asks of the streams of a GPU, for one queue or two**: the copies' stream carries
/// copies alone, integer facts pass on the steps' stream, and of two events with more than one
/// launch neither is a copy, and the plan orders the two.
pub proof fn lemma_two_streams(d: Deployment, r: Run)
    requires
        joints_ordered(d),
        logs_on_streams(r) && copies_plain(d, r),
        walk_ctx(d, r),
    ensures
        at_most_two_streams(d, r),
        facts_in_line(d, r),
        joints_in_line(d, r),
{
    reveal(copies_plain);
    assert(at_most_two_streams(d, r)) by {
        reveal(at_most_two_streams);
        reveal(logs_on_streams);
        reveal(log_on_queues);
        assert forall|dev: DeviceId| #[trigger]
            r.logs.contains_key(dev) && !is_host(d.devices, dev) implies exists|
            steps: nat,
            copies: nat,
        |
            two_streams(d, r, dev, steps, copies) by {
            assert forall|n: int|
                0 <= n < r.logs[dev].len() && !(
                #[trigger] r.logs[dev][n] is Saw) implies entry_stream(r.logs[dev][n]) == Some(
                STEPS as nat,
            ) || (entry_stream(r.logs[dev][n]) == Some(COPY_QUEUE as nat) && may_use_copy_stream(
                d,
                r,
                dev,
                r.logs[dev][n],
            )) by {
                assert(on_queues(r.logs[dev][n], true));
            }
            assert(two_streams(d, r, dev, STEPS as nat, COPY_QUEUE as nat)) by {
                reveal(two_streams);
            }
        }
    }
    assert(facts_in_line(d, r)) by {
        reveal(facts_in_line);
        assert forall|dev: DeviceId, n1: int, n2: int, e1: EventRef, e2: EventRef|
            !is_host(d.devices, dev) && #[trigger] logged(r.logs, dev, n1, e1) && #[trigger] logged(
                r.logs,
                dev,
                n2,
                e2,
            ) && event_of(d, r, e1).int_post.len() > 0 && reads_a_fact(
                d,
                r,
                e2,
            ) implies entry_stream(r.logs[dev][n1]) == entry_stream(r.logs[dev][n2]) by {
            reveal(entry_has);
            if entry_stream(r.logs[dev][n1]) != entry_stream(r.logs[dev][n2]) {
                lemma_one_off_step_stream(r, dev, n1, n2, e1, e2);
            }
        }
    }
    reveal(walk_ctx);
    lemma_ops_name_events(d, r);
    assert forall|i: int, i2: int, dev: DeviceId|
        0 <= i < r.trace.ops.len() && 0 <= i2 < r.trace.ops.len() && ev_of(d, r, i).launches.len()
            > 1 && ev_of(d, r, i2).launches.len() > 1 implies !#[trigger] two_lines(
        d,
        r,
        i,
        i2,
        dev,
    ) && !side_by_side(d, r, dev, op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2])) by {
        let (o, o2) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
        if side_by_side(d, r, dev, o, o2) {
            lemma_submission_prefix_rules(d, r);
            reveal(side_by_side);
            let n = choose|n: int| #[trigger]
                logged(r.logs, dev, n, o) && logged(r.logs, dev, n, o2);
            lemma_logged_event(d, r, dev, n, o);
            lemma_logged_event(d, r, dev, n, o2);
            assert(event_of(d, r, o) == ev_of(d, r, i) && event_of(d, r, o2) == ev_of(d, r, i2))
                by {
                reveal(ops_name_events);
            }
            lemma_joints_planned(d, r, o, o2, dev);
        }
        if two_lines(d, r, i, i2, dev) {
            reveal(entry_has);
            reveal(one_line);
            let (e1, e2) = (op_ref(r.trace.ops[i]), op_ref(r.trace.ops[i2]));
            let n1 = lemma_gpu_part_logged(d, r, i, dev);
            let n2 = lemma_gpu_part_logged(d, r, i2, dev);
            assert(entry_stream(r.logs[dev][n1]) != entry_stream(r.logs[dev][n2]));
            lemma_one_off_step_stream(r, dev, n1, n2, e1, e2);
        }
    }
    reveal(joints_in_line);
}

} // verus!
