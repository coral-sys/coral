//! **What the session must provide about staging slots and the order of host work**
//! (`staging_order_facts`), for the lemmas of `producer`. The running session proves each line from
//! its invariant (`execution_state::steps::lines`).
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::order::host_live::host_parts_ordered;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::last_use::slot_uses_knew_earlier;
#[cfg(verus_keep_ghost)]
use crate::session::rules::kept_waits::{restored_slot_users_write, restored_slots_whole};
#[cfg(verus_keep_ghost)]
use crate::session::rules::slots_kept::{one_entry, slot_cover, staged_reads};
#[cfg(verus_keep_ghost)]
use crate::session::session_run::SessionParts;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// **The lines of physical safety** about staging slots and the order of host work.
#[verifier::opaque]
pub open spec fn staging_order_facts<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    d: Deployment,
    r: Run,
) -> bool {
    // A staging slot is not written while an upload may still read it.
    &&& slots_kept(
        d,
        r,
    )
    // Each use of a slot knew the uses before it. If a copy reads a slot back to a GPU, only copies
    // into it write that slot, and the slot is all the host memory that the copy names.
    // `kept_uploads_ok` depends on these three.
    &&& slot_uses_knew_earlier(h.sides, (h.lists.0, h.lists.1)) && restored_slot_users_write(
        d,
        r,
        h.sides,
        h.lists.0,
    ) && restored_slots_whole(
        d,
        r,
        h.lists.0,
    )
    // The ownership of memory depends on this: parts of different records that share host memory
    // are joined by waits.
    &&& host_parts_ordered(
        d,
        r,
    )
    // The staging slots and outboxes, and which part used which. `upload_ends_fit` follows from
    // these three, `uploads_filled` and `entries_checked`.
    &&& slot_cover(d, r, h.uses.0)
    &&& staged_reads(d, r, h.uses.0)
    &&& one_entry(r.logs, h.uses.0, h.uses.1)
}

} // verus!
