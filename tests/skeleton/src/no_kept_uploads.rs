//! **The runs of these controls send nothing back that came from a card**, so each keeps the rule
//! of kept sources (`kept_uploads_ok`) with nothing to show: either none of its calls is an upload,
//! or no event of its plans fills a host buffer. The runs that do send such a slot, and what is
//! wrong with them, are the core's own (`coral_theorems`' `submit::kept_controls`).
#[cfg(verus_keep_ghost)]
use crate::{control_fixture::ex_view, run_prefix_controls::cut_frame, submit_controls::dev};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::host_static::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::submit::kept::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
use vstd::prelude::*;

verus! {

/// Without a staged entry there is no upload (`uploads_staged`), so none is out of a kept source.
pub(crate) proof fn lemma_unstaged_kept(d: Deployment, r: Run)
    requires
        uploads_staged(d, r),
        forall|x: DeviceId, n: int|
            #![trigger r.logs[x][n]]
            r.logs.contains_key(x) && 0 <= n < r.logs[x].len() ==> !staged_at(r, x, n),
    ensures
        kept_uploads_ok(d, r),
{
    reveal(uploads_staged);
    reveal(kept_uploads_ok);
    reveal(kept_upload);
    assert forall|x: DeviceId, n: int, e: EventRef| !#[trigger] kept_upload(d, r, x, n, e) by {
        if kept_upload(d, r, x, n, e) {
            assert(!staged_at(r, x, n));
            assert(r.logs[x][n]->Op_at == e) by {
                reveal(entry_has);
            }
        }
    }
}

/// Where no event writes a host buffer that it names, no slot is one that a card filled.
pub(crate) proof fn lemma_unfilled_kept(d: Deployment, r: Run)
    requires
        forall|q: nat, u: int, j: int, b: BufferId| #[trigger]
            names_host_buffer(d, q, u, j, b) ==> !event_writes_buffer(
                contract_of(d, q, u).events[j],
                b,
            ),
    ensures
        kept_uploads_ok(d, r),
{
    reveal(kept_uploads_ok);
    reveal(kept_upload);
    assert forall|x: DeviceId, n: int, e: EventRef| !#[trigger] kept_upload(d, r, x, n, e) by {
        if kept_upload(d, r, x, n, e) {
            let q = r.invocations[e.step as int].plan;
            let b = choose|b: BufferId| #[trigger]
                kept_source(d, q, b) && event_touches(event_of(d, r, e), b);
            reveal(kept_source);
            let s = choose|s: ReadbackBuffer| #[trigger] copies_fit(d, q, b, s);
            reveal(copies_fit);
            reveal(copies_only);
            let (u, j) = choose|u: int, j: int| #[trigger] names_host_buffer(d, s.q, u, j, s.b);
            assert(names_host_buffer(d, s.q, u, j, s.b));
        }
    }
}

/// Plans over the frame of two buffers (`cut_frame`), both of them on cards.
pub(crate) proof fn lemma_cards_kept(d: Deployment, r: Run)
    requires
        forall|q: int| 0 <= q < d.plans.len() ==> (#[trigger] d.plans[q]).frame == cut_frame(),
        !is_host(d.devices, dev(1)) && !is_host(d.devices, dev(2)),
    ensures
        kept_uploads_ok(d, r),
{
    reveal(names_host_buffer);
    assert forall|q: nat, u: int, j: int, b: BufferId|
        !#[trigger] names_host_buffer(d, q, u, j, b) by {
        if names_host_buffer(d, q, u, j, b) {
            assert(d.plans[q as int].frame == cut_frame());
            assert(b.0 < 2 && buffer_device(cut_frame(), b) == dev(b.0 + 1));
        }
    }
    lemma_unfilled_kept(d, r);
}

/// Plans over that frame whose second buffer may be a host's: their events write the first one
/// alone, or nothing.
pub(crate) proof fn lemma_first_written_kept(d: Deployment, r: Run)
    requires
        forall|q: int| 0 <= q < d.plans.len() ==> (#[trigger] d.plans[q]).frame == cut_frame(),
        !is_host(d.devices, dev(1)),
        forall|q: nat, u: int, j: int|
            q < d.plans.len() && #[trigger] plan_event(d, q, u, j) ==> ({
                let w = contract_of(d, q, u).events[j].writes;
                w == Seq::<View>::empty() || w == seq![ex_view(0, true)]
            }),
    ensures
        kept_uploads_ok(d, r),
{
    assert forall|q: nat, u: int, j: int, b: BufferId| #[trigger]
        names_host_buffer(d, q, u, j, b) implies !event_writes_buffer(
        contract_of(d, q, u).events[j],
        b,
    ) by {
        reveal(names_host_buffer);
        reveal(event_writes_buffer);
        assert(d.plans[q as int].frame == cut_frame());
        assert(b.0 < 2 && buffer_device(cut_frame(), b) == dev(b.0 + 1));
        assert(plan_event(d, q, u, j) && b == BufferId(1));
    }
    lemma_unfilled_kept(d, r);
}

} // verus!
