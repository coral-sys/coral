//! **What the session must provide about the host's own work**: where it reads and writes, what it
//! computed, and the weights that it read from the checkpoint. The lemmas of `producer` use these
//! lines, and the running session proves each from its invariant (`execution_state::steps::lines`).
//! The lines of physical safety use none of the lines of serving.
//!
//! Two facts about the run are stated here: `host_works_fit` and `sources_kept`.
#[cfg(verus_keep_ghost)]
use crate::session::host_meets::engine_units_meet;
#[cfg(verus_keep_ghost)]
use crate::session::host_physical::{op_args, op_event, work_fits};
#[cfg(verus_keep_ghost)]
use crate::session::host_sources::{all_sources_in, lemma_shown_sources, unit_sources_in};
#[cfg(verus_keep_ghost)]
use crate::session::pinned_ingress::{facts_given, starts_with};
#[cfg(verus_keep_ghost)]
use crate::session::session_run::SessionParts;
#[cfg(verus_keep_ghost)]
use crate::session::upload_fit::uploads_filled;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    host_works_in_views, names_honest, sources_apart, work_in_views, HostWorkEntry,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::past_run::writes_miss_any;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// Every host entry that `ran` names did work that fits the contract event of its op (`work_fits`).
/// The session's invariant provides it: the work item names the kernel's unit, that unit is bound
/// at the record's arguments, its run left the slot's bytes (`runs`), and its contract is the
/// plan's. The statement covers every memory, not only the one from which the op started, since the
/// kernel's lemma holds for any memory (`HostKernel::lemma_fits`) and the view of a host read loads
/// no word.
#[verifier::opaque]
pub open spec fn host_works_fit(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, n)) ==> forall|m: Mem| #[trigger]
            work_fits(ran[(h, n)], op_event(d, r, i), op_args(r, i), m)
}

/// It follows that host work keeps to the views of its events, which `run-host-truthful` requires.
pub proof fn lemma_works_in_views(d: Deployment, r: Run, ran: IMap<(DeviceId, int), HostWorkEntry>)
    requires
        host_works_fit(d, r, ran),
    ensures
        host_works_in_views(d, r, ran),
{
    reveal(host_works_fit);
    reveal(host_works_in_views);
    assert forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && #[trigger] logged(
            r.logs,
            h,
            n,
            op_ref(r.trace.ops[i]),
        ) && ran.contains_key((h, n)) implies forall|m: Mem| #[trigger]
        work_in_views(
            ran[(h, n)],
            contract_of(
                d,
                r.trace.ops[i].plan,
                r.trace.ops[i].unit as int,
            ).events[r.trace.ops[i].local as int],
            r.invocations[r.trace.ops[i].step as int].args,
            m,
        ) by {
        let (w, e, a) = (ran[(h, n)], op_event(d, r, i), op_args(r, i));
        assert forall|m: Mem| #[trigger] work_in_views(w, e, a, m) by {
            assert(work_fits(w, e, a, m));
            reveal(work_fits);
        }
    }
}

/// There is a set of bytes (the session's inboxes and the weights' host buffers) that contains
/// every byte that a host unit reads as its source, and no event of any record writes a byte of it.
/// It covers every unit that `ran` names, even if the trace does not show its op.
#[verifier::opaque]
pub closed spec fn sources_kept(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> bool {
    exists|src: ISet<Addr>| #[trigger] all_sources_in(d, ran, src) && writes_miss_any(d, r, src)
}

/// `sources_kept` holds if such a set is given.
pub proof fn lemma_sources_kept(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    src: ISet<Addr>,
)
    requires
        all_sources_in(d, ran, src),
        writes_miss_any(d, r, src),
    ensures
        sources_kept(d, r, ran),
{
    reveal(sources_kept);
}

/// The set of bytes that `sources_kept` states.
pub proof fn lemma_kept_sources(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
) -> (src: ISet<Addr>)
    requires
        sources_kept(d, r, ran),
    ensures
        all_sources_in(d, ran, src) && unit_sources_in(d, r, ran, src),
        writes_miss_any(d, r, src),
{
    reveal(sources_kept);
    let src = choose|src: ISet<Addr>| #[trigger]
        all_sources_in(d, ran, src) && writes_miss_any(d, r, src);
    lemma_shown_sources(d, r, ran, src);
    src
}

/// **The lines of physical safety** about the host's own work.
#[verifier::opaque]
pub open spec fn host_work_physical_facts<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
) -> bool {
    // Where the host's own work reads and writes.
    &&& host_works_fit(d, r, h.sides.ran())
    &&& names_honest(h.sides.ran())
    &&& sources_apart(h.sides.ran())
    &&& sources_kept(
        d,
        r,
        h.sides.ran(),
    )
    // Each finished upload has its fill, and copies what the fill left.
    &&& uploads_filled(d, r, h.sides.ran())
}

/// **The lines of serving** about the host's own work.
#[verifier::opaque]
pub open spec fn host_work_serving_facts<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
    k: nat,
) -> bool {
    // The pinned leaves, which are weights and padding (`lemma_pinned_ingress_through`): the run
    // starts with the weights that startup fixed and with a load record. If that record was
    // submitted whole, a host unit of it read each weight from the checkpoint's bytes.
    &&& starts_with(r, h.links, h.loaded_weights)
    &&& facts_given(
        d,
        r,
        h.sides.ran(),
        h.loaded_weights,
    )
    // What the host's own work computed.
    &&& engine_units_meet(h.fixed_at_startup.sem, d, r, k)
}

} // verus!
