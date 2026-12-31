//! Why each entry that the runner submits is right (the core's `submitted_launches_ok`): what its
//! calls received is what the part's launches expect. The backend's packer states its result for
//! every memory (`packs`); the core asks for it at the event's start memory and the record's
//! arguments (`calls_match_launches`). When the pack's input is the plan's launches of the event
//! and the record's arguments, the first gives the second.
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::packs;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::Deployment;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::Launch;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{
    event_of, launches_on, sent_matches, calls_match_launches, EventRef, Run, Sent,
};
use vstd::prelude::*;

verus! {

/// Every index that `launches_on` gives is a launch of the list.
pub proof fn lemma_launches_on_range(ls: Seq<Launch>, dev: DeviceId)
    ensures
        forall|t: int|
            0 <= t < launches_on(ls, dev).len() ==> 0 <= #[trigger] launches_on(ls, dev)[t]
                < ls.len(),
{
    broadcast use Seq::lemma_filter_contains_rev;

    let idx = launches_on(ls, dev);
    assert forall|t: int| 0 <= t < idx.len() implies 0 <= #[trigger] idx[t] < ls.len() by {
        assert(idx.contains(idx[t]));
    }
}

/// **The calls of a packed op are the expected ones**: if it is packed from the event's launches
/// and the record's arguments, its calls are what the core asks of the part's entry.
pub proof fn lemma_packs_sents(d: Deployment, r: Run, e: EventRef, dev: DeviceId, ss: Seq<Sent>)
    requires
        packs(
            event_of(d, r, e).launches,
            dev,
            r.invocations[e.step as int].args,
            r.invocations[e.step as int].units[e.unit as int].events[e.local as int].m0,
            ss,
        ),
    ensures
        calls_match_launches(d, r, e, dev, ss),
{
    reveal(packs);
    reveal(calls_match_launches);
    reveal(sent_matches);
    lemma_launches_on_range(event_of(d, r, e).launches, dev);
}

} // verus!
