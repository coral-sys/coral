//! **An occurrence for whose completion a call on another device waited has only that part**
//! (`host_waits_single`). This comes from the session's list (`listed`): every event in it that
//! gives a `Done` to a later call runs on one device (`dones_single`, and `parts_covered` for a
//! launch, which gives one only if the session has one device).
//!
//! A wait is backed by a `Done` that its own entry knows (`waits_backed`, from `holds_run`), and
//! names a part of an event of the run (`waits_named`). If the wait is on another device, that
//! `Done` belongs to an event with one part (`lemma_known_one_owner`), and the run's record of that
//! occurrence runs the listed plan. Every clause is read per log entry. So this holds for any
//! number of devices, whether or not a record is in flight, and after a record that stopped
//! halfway.
//!
//! The plan alone does not give it. A host read waits on its own device for a part on a GPU, and
//! only the list says that this part is a readback and not one rank of a collective. A `Saw` does
//! know the `Done` of a collective's part, but it waits for nothing.
//!
//! These premises are proved elsewhere: `listed`, which the session keeps; `dones_single`, since
//! the listed items are events of their plans (`lemma_item_single`, `lemma_read_single`);
//! `parts_covered`, since each record has all items of its plan; and that the run has one record of
//! the same plan for each listed one (`written`).
//!
//! This file proves a premise of the submission rules, so it uses none of the facts that rest on
//! those rules.
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::held::waits_backed;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::{LoggedHostRead, InvocationSubmission};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::listed;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::listed::one_owner::{
    dones_single, lemma_known_one_owner, one_owner, part_of_plan, parts_covered,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::logged_all::ExitReads;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use super::uploads_staged::lemma_log_row;
#[cfg(verus_keep_ghost)]
use crate::session::rules::waits_known::host_waits_single;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::written::SubmittedInvocation;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **An occurrence for whose completion a call on another device waited has only that part.** `l`
/// is the session's list. The run has one record for each listed one, with the same plan.
pub proof fn lemma_host_waits_single<'a, B: Backend, K: HostKernel<B>>(
    k: (K, Seq<K::Unit>),
    sides: &Sides<B>,
    l: (Seq<InvocationSubmission<'a>>, Seq<LoggedHostRead>, Seq<SubmittedInvocation>),
    d: Deployment,
    r: Run,
    xs: ExitReads,
)
    requires
        listed(k, *sides, l, d),
        dones_single(d, *sides, l),
        parts_covered(d, *sides, xs, l),
        waits_named(d, r),
        sides.inv(),
        sides.logs_are(r.logs),
        waits_backed(r),
        r.invocations.len() == l.2.len(),
        forall|q: int| 0 <= q < l.2.len() ==> (#[trigger] r.invocations[q]).plan == l.2[q].plan,
    ensures
        host_waits_single(d, r),
{
    reveal(host_waits_single);
    assert forall|dev: DeviceId, n: int, e: EventRef, x: DeviceId, y: DeviceId|
        r.logs.contains_key(dev) && 0 <= n < r.logs[dev].len() && #[trigger] entry_waits(
            r.logs[dev][n],
        ).contains(Wait::HostObserved(e, x)) && x != dev && #[trigger] parts(d, r, e).contains(
            y,
        ) implies y == x by {
        reveal(waits_backed);
        let num = choose|num: nat| #[trigger] knew(r, dev, n, Know::Done(r.sid, num, e, x));
        let owner = lemma_log_row(*sides, r, dev);
        assert(is_event(d, r, e) && parts(d, r, e).contains(x)) by {
            reveal(waits_named);
            let w = Wait::HostObserved(e, x);
            assert(entry_waits(r.logs[dev][n]).contains(w) && wait_ref(w) == e && wait_dev(w) == x);
        }
        assert(r.invocations[e.step as int].plan == l.2[e.step as int].plan);
        assert(part_of_plan(d, l.2[e.step as int].plan, e, x));
        lemma_known_one_owner(k, *sides, l, (d, xs), owner, n, (r.sid, num, e, x));
        reveal(one_owner);
    }
}

/// **Refused: a wait from another device for one part of an occurrence with two parts.** A run in
/// which a call waits like that violates `host_waits_single`.
pub proof fn lemma_two_parts_refused(
    d: Deployment,
    r: Run,
    dev: DeviceId,
    n: int,
    e: EventRef,
    x: DeviceId,
    y: DeviceId,
)
    requires
        r.logs.contains_key(dev),
        0 <= n < r.logs[dev].len(),
        entry_waits(r.logs[dev][n]).contains(Wait::HostObserved(e, x)),
        x != dev,
        parts(d, r, e).contains(y),
        y != x,
    ensures
        !host_waits_single(d, r),
{
    reveal(host_waits_single);
}

} // verus!
